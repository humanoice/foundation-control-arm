"""Talk to the SO-101 arm: GPT-Live listens and speaks, Claude Fable 5.2 does the work.

Run with:  uv run voice-command
Simulate:  uv run voice-command --sim       (MuJoCo, no hardware needed)
Watch it:  uv run mjpython -m foundation_control_arm.voice --sim --viewer

How the pieces fit:

    you --voice--> GPT-Live --"delegation"--> this script --> Claude --tools--> arm + cameras
    you <--voice-- GPT-Live <--"commentary"-- this script <-- Claude's progress text

GPT-Live's version of a tool call is a *delegation*: when it decides a request needs the arm,
it sends `session.delegation.created`. That event carries only an ID, not the task text, so we
build the task from the live transcript of what you said. Every sentence Claude writes while
it works goes back as `session.commentary.append`, which GPT-Live paraphrases out loud.

Uses the computer's own speaker and microphone. GPT-Live would hear its own voice through the
mic, so by default the mic sends silence while GPT-Live is talking (half duplex). With
headphones, pass --full-duplex so you can talk over it.
"""

import argparse
import asyncio
import base64
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from openai import AsyncOpenAI

from . import Arm, ClaudeBrain, make_arm, make_parser, run_task, system_prompt

LIVE_MODEL = "gpt-live-1.1"
SAMPLE_RATE = 24000  # Live PCM audio: mono, 16-bit little-endian, 24 kHz both ways
CHUNK_MS = 40  # microphone audio is sent in pieces this long
ECHO_TAIL_S = 0.5  # keep the mic muted this long after the speaker goes quiet (room echo)
SPEECH_LEVEL = 600  # a 16-bit sample louder than this (about -35 dBFS) means GPT-Live is talking
TRANSCRIPT_SETTLE_S = 0.6  # wait for the last words of your request to be transcribed
MAX_COMMENTARY_CHARS = 1500  # a commentary append is limited to 500 tokens
STOP_WORDS = re.compile(r"\b(stop|cancel|halt|abort|freeze|wait)\b", re.IGNORECASE)

# Instructions for GPT-Live: the voice and the conversation, not the robotics.
LIVE_INSTRUCTIONS = """You are the voice of a robot lab assistant. You talk with the operator, \
who is next to an SO-101 robot arm on a table watched by two cameras.

Voice and delivery: speak like a strong, confident man. Low, steady, grounded voice from the \
chest. Firm and decisive, calm and unhurried, like an experienced engineer in charge of the \
lab. Short, punchy sentences. No upspeak, no giggling, no filler words.

You cannot see or move anything yourself. A robotics agent called Claude controls the arm and \
the cameras. Delegate whenever the operator asks the arm to do something, asks about what is \
on the table or what the arm sees, or says stop. Delegate as soon as the operator has finished \
asking. Only ask a question first if the request is genuinely unclear.

While a delegated task runs you receive progress updates from Claude. Pass each one on right \
away as a short, natural spoken sentence. Never invent progress or results you did not \
receive. When the task is finished, say the outcome in one sentence, then wait quietly for the \
next command.

Keep your own replies short. You may answer small talk yourself."""

# Added to the arm-control prompt: Claude's text is now spoken, so it should narrate.
VOICE_NOTE = """

You are being driven by voice. A voice assistant hears the operator and passes their request \
to you as a speech transcript, which may contain recognition errors, so interpret it sensibly. \
Everything you write is read aloud to the operator while you work. Before each tool call, \
write one short spoken-style sentence saying what you are about to do and why, for example \
"I can see the red cube on the left, moving above it now." Use plain sentences: no markdown, \
lists or long numbers. When the task is done, or if you cannot do it, finish with one or two \
sentences saying what happened. If the request is a question about the scene, look and \
answer it."""


def voice_setting(voice: str) -> str | dict[str, str]:
    """Built-in voices go by name; a custom designed voice goes by its ID."""
    return {"id": voice} if voice.startswith("voice_") else voice


class Speaker:
    """Plays GPT-Live's audio on the default output device and tracks when it is talking."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._last_sound = 0.0
        self._stream = sd.RawOutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=self._callback
        )
        self._stream.start()

    def _callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        # Runs on the audio thread: hand over whatever audio we have, pad the rest with silence.
        size = len(outdata)
        with self._lock:
            chunk = bytes(self._buffer[:size])
            del self._buffer[:size]
        # GPT-Live streams audio even while silent, so only a loud chunk counts as talking.
        samples = np.frombuffer(chunk[: len(chunk) // 2 * 2], np.int16).astype(np.int32)
        if samples.size and np.abs(samples).max() > SPEECH_LEVEL:
            self._last_sound = time.monotonic()
        outdata[: len(chunk)] = chunk
        outdata[len(chunk) :] = b"\x00" * (size - len(chunk))

    def play(self, pcm: bytes) -> None:
        with self._lock:
            self._buffer.extend(pcm)

    def clear(self) -> None:
        """Drop audio not played yet, so the operator can interrupt."""
        with self._lock:
            self._buffer.clear()

    def talking(self) -> bool:
        """True while the speaker plays speech (and briefly after, for the room's echo)."""
        return time.monotonic() - self._last_sound < ECHO_TAIL_S

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class VoiceAssistant:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.loop = asyncio.get_running_loop()
        # One worker thread owns the arm: every arm and Claude call happens there, one at a
        # time. (MuJoCo's renderer must also stay on the thread that created it.)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.arm: Arm | None = None
        self.brain: ClaudeBrain | None = None  # Claude remembers earlier tasks in its history
        self.connection: Any = None
        self.speaker = Speaker()
        self.mic_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.started = False  # mic audio is dropped until GPT-Live is ready for it
        self.task_running = False
        self.cancel = threading.Event()
        self.background: set[asyncio.Task[None]] = set()
        # What you said since the last delegation, as transcript fragments.
        self.user_fragments: list[str] = []
        self.last_speaker = ""

    # ---------- startup and shutdown ----------

    async def run(self) -> None:
        print("Connecting to the arm...")
        self.arm = await self.loop.run_in_executor(self.executor, make_arm, self.args)
        self.brain = ClaudeBrain(system_prompt(self.arm) + VOICE_NOTE, self.args.effort)

        mic = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=SAMPLE_RATE * CHUNK_MS // 1000,
            callback=self._on_mic,
        )
        print("Connecting to GPT-Live...")
        try:
            async with AsyncOpenAI().live.connect() as connection:
                self.connection = connection
                await connection.session.start(
                    session={
                        "model": LIVE_MODEL,
                        "instructions": LIVE_INSTRUCTIONS,
                        "audio": {
                            "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                            "output": {"voice": voice_setting(self.args.voice)},
                        },
                        "delegation": {"type": "client"},  # we do the work, not OpenAI
                    },
                    event_id="start",
                )
                mic.start()
                try:
                    await self._handle_events()
                finally:
                    mic.stop()
                    mic.close()
        finally:
            await self._shutdown()

    async def _shutdown(self) -> None:
        self.cancel.set()  # a running task stops after its current move
        for task in self.background:
            task.cancel()
        self.speaker.close()
        if self.arm is not None:
            print("\nWaiting for the arm to finish its current move...")
            await self.loop.run_in_executor(self.executor, self.arm.close)  # arm goes limp
        self.executor.shutdown()

    # ---------- audio ----------

    def _on_mic(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        # Runs on the audio thread; hand the chunk to the event loop.
        if self.started:
            self.loop.call_soon_threadsafe(self.mic_queue.put_nowait, bytes(indata))

    async def _send_microphone(self) -> None:
        while True:
            chunk = await self.mic_queue.get()
            if not self.args.full_duplex and self.speaker.talking():
                # Silence keeps the audio stream continuous without feeding back our own voice.
                chunk = bytes(len(chunk))
            await self.connection.session.input_audio.append(
                audio=base64.b64encode(chunk).decode("ascii")
            )

    # ---------- events from GPT-Live ----------

    async def _handle_events(self) -> None:
        async for event in self.connection:
            match event.type:
                case "session.started":
                    print("Ready. Speak a command (Ctrl+C to quit).")
                    self.started = True
                    self._spawn(self._send_microphone())
                    await self._say(None, "The SO-101 arm is connected and ready. What should it do?")
                case "session.output_audio.delta":
                    self.speaker.play(base64.b64decode(event.delta))
                case "session.input_transcript.delta":
                    self.user_fragments.append(event.delta)
                    self._print_transcript("You", event.delta)
                    if self.args.full_duplex:
                        self.speaker.clear()  # you are talking over it: stop playback
                case "session.output_transcript.delta":
                    self._print_transcript("GPT-Live", event.delta)
                case "session.delegation.created":
                    if event.delegation.target == "client":
                        self._spawn(self._on_delegation(event.delegation.id))
                case "error":
                    print(f"\n[GPT-Live error] {event.error}")
                case "info":
                    print(f"\n[GPT-Live] {event.message}")
                case "session.closed":
                    print(f"\n[session closed: {event.reason}]")
                    return

    def _print_transcript(self, who: str, delta: str) -> None:
        if who != self.last_speaker:
            print(f"\n{who}: ", end="")
            self.last_speaker = who
        print(delta, end="", flush=True)

    def _spawn(self, coroutine: Any) -> None:
        task = asyncio.create_task(coroutine)
        self.background.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        self.background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            print(f"\n[background task failed] {task.exception()!r}")

    # ---------- delegations: the "tool call" ----------

    def _take_request(self) -> str:
        """Everything you said since the previous delegation."""
        request = "".join(self.user_fragments).strip()
        self.user_fragments.clear()
        return request

    async def _say(self, delegation_id: str | None, text: str) -> None:
        await self.connection.session.commentary.append(
            delegation_id=delegation_id, content=text[:MAX_COMMENTARY_CHARS]
        )

    async def _on_delegation(self, delegation_id: str) -> None:
        await asyncio.sleep(TRANSCRIPT_SETTLE_S)
        request = self._take_request()
        print(f"\n[task for Claude] {request or '(no transcript)'}")
        self.last_speaker = ""

        if self.task_running:  # the arm can only do one thing at a time
            if STOP_WORDS.search(request):
                self.cancel.set()
                await self._say(delegation_id, "Stopping. The arm halts after its current move.")
            else:
                await self._say(
                    delegation_id,
                    "The arm is still busy with the previous task. Say stop to cancel it, "
                    "or ask again when it is done.",
                )
            return
        if not request:
            await self._say(delegation_id, "I didn't catch the request. Could you say it again?")
            return

        self.task_running = True
        self.cancel.clear()
        try:
            await self.loop.run_in_executor(self.executor, self._work, delegation_id, request)
            # Silent context: tells GPT-Live the job is over without dictating more speech.
            await self.connection.session.thinking.append(
                delegation_id=delegation_id,
                content="Claude has finished this task. The arm is idle and ready for the next command.",
            )
        except Exception as error:  # report any failure out loud instead of going quiet
            print(f"\n[task failed] {error!r}")
            await self._say(delegation_id, f"The arm task failed: {error}")
        finally:
            self.task_running = False

    def _work(self, delegation_id: str, request: str) -> None:
        """Runs on the arm's worker thread: the same Claude loop as the text version."""
        assert self.arm is not None and self.brain is not None
        start = len(self.brain.messages)

        def speak(text: str) -> None:  # called for each piece of text Claude writes
            future = asyncio.run_coroutine_threadsafe(self._say(delegation_id, text), self.loop)
            future.result(timeout=10)

        try:
            finished = run_task(
                self.brain,
                self.arm,
                f"The operator said: {request}",
                on_text=speak,
                should_stop=self.cancel.is_set,
            )
        except Exception:
            del self.brain.messages[start:]  # forget the broken exchange so the next task still works
            raise
        if not finished:
            speak("Stopped as you asked.")


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument(
        "--voice",
        default="meridian",
        help="GPT-Live voice: a built-in name (deep male: meridian, stone, cinder) "
        "or a custom voice ID (voice_...)",
    )
    parser.add_argument(
        "--full-duplex",
        action="store_true",
        help="keep the mic open while GPT-Live talks (use headphones, or it hears itself)",
    )
    args = parser.parse_args()

    load_dotenv()

    async def run() -> None:  # the assistant must be created inside the running event loop
        await VoiceAssistant(args).run()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()

"""Let an AI model drive an SO-101 follower arm through tool calls.

Pick the model with --provider: claude (Claude Fable 5.2, the default) or chatgpt (GPT-6.2 Astra).

Run with:  uv run foundation-control-arm [--provider chatgpt]
Simulate:  uv run foundation-control-arm --sim            (MuJoCo, no hardware needed)
Watch it:  uv run mjpython -m foundation_control_arm --sim --viewer
"""

import argparse
import base64
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anthropic
import cv2
import numpy as np
import openai
from dotenv import load_dotenv
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from .cartesian import ARM_JOINTS, REACH_CM, Cartesian

CLAUDE_MODEL = "claude-fable-5-2"  # --provider claude, through Anthropic's Messages API
CHATGPT_MODEL = "gpt-6.2-astra"  # --provider chatgpt, through OpenAI's Responses API
EFFORTS = ["low", "medium", "high", "xhigh"]
DEFAULT_PORT = "/dev/tty.usbmodem5B901522151"
DEFAULT_ID = "humanoice_follower_arm"
JOINTS = [*ARM_JOINTS, "gripper"]
GRIPPER_FIELDS = ("x", "y", "z", "pitch", "wrist_roll", "gripper")  # one move_gripper_to waypoint

# Motion tuning. The motors run at full speed: there is no per-step clamp, so a waypoint is
# one jump to the goal and we only wait for the arm to get there.
ARRIVE_TOLERANCE = 2.0  # degrees (gripper: percent) at which a waypoint counts as reached
MOVE_TIMEOUT_S = 2.5  # give up waiting on a waypoint after this long
POLL_S = 0.03
STILL_DEG = 0.3  # a poll in which no joint moves more than this counts as "not moving"
STALL_POLLS = 5  # consecutive polls without motion (e.g. gripper closed on an object) = done
SETTLE_S = 0.1  # after a move, let the cameras catch up with the final pose
IMAGE_MAX_WIDTH = 768
JPEG_QUALITY = 80  # image tokens depend on pixel size, not file size: smaller files upload faster

SYSTEM = """You control a 6-DOF SO-101 robot arm in a lab through tools. Two cameras watch \
it: "top" looks down on the whole workspace and "wrist" is mounted on the arm and looks along \
the gripper. Every tool result includes a fresh image from each, the gripper tip position and \
the measured joint positions.

Work fast and decisively. The arm moves at full motor speed and the operators accept the \
risk, so make large confident moves instead of creeping in small increments. Each tool call \
costs seconds of round trip, so chain several waypoints in one move_joints call whenever you \
can predict the path (approach, descend, grip, lift), and only stop to look when you need \
the image to decide the next move.

Prefer move_gripper_to: you give the gripper tip a position and the joint angles are solved \
for you. Positions are in centimetres in a frame fixed to the arm's base. The origin is on \
the table directly below the arm's vertical rotation axis; +x is forward, away from the base; \
+y is to the arm's left; +z is up, so z is the tip's height above the table. The tip reaches \
about {reach} cm from the origin. Pitch is how far the gripper points below horizontal: 90 is \
straight down (the usual choice for picking from above), 0 is level. The arm does not move in \
a straight line between waypoints, so add a waypoint above an object before descending onto it.

The coordinates come from a nominal model of the arm, so expect errors of a centimetre or \
two, and nothing tells you where objects are in this frame: estimate from the images, move, \
then correct using the wrist camera and the reported tip position.

Use move_joints only when you need a specific joint angle. Joint units are degrees, 0 being \
the middle of each joint's range; the gripper is 0 (closed) to 100 (open) in both tools. If a \
reported position stops short of the target, the arm hit something or is holding an object.

Joint limits:
{limits}"""

def waypoints_schema(fields: tuple[str, ...] | list[str], required: tuple[str, ...] = ()) -> dict[str, Any]:
    """Input schema for a tool that takes a list of waypoints, each a dict of numbers."""
    waypoint: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {field: {"type": "number"} for field in fields},
    }
    if required:
        waypoint["required"] = list(required)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["waypoints"],
        "properties": {"waypoints": {"type": "array", "minItems": 1, "items": waypoint}},
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "move_gripper_to",
        "description": (
            "Move the gripper tip through one or more waypoints in order, at full speed. Each "
            "waypoint gives the tip position x, y, z in centimetres in the base frame. Optional "
            "per waypoint: pitch in degrees (90 = pointing straight down, 0 = level; defaults "
            "to the current pitch and gives way if the position is not reachable at that "
            "angle), wrist_roll in degrees (rotates the jaws about the gripper's own axis) and "
            "gripper (0 closed to 100 open). A waypoint may repeat the previous position to "
            "only open or close the gripper. Nothing moves if any waypoint is out of reach. "
            "Returns camera images, the tip position and the joint positions after the last "
            "waypoint."
        ),
        "input_schema": waypoints_schema(GRIPPER_FIELDS, required=("x", "y", "z")),
    },
    {
        "name": "move_joints",
        "description": (
            "Move the arm through one or more joint-angle waypoints in order, at full speed. "
            "Each waypoint maps joint names to target positions; joints left out of a waypoint "
            "hold their position. Returns the same observation as move_gripper_to."
        ),
        "input_schema": waypoints_schema(JOINTS),
    },
    {
        "name": "look",
        "description": "Get fresh camera images, the tip position and the joint positions without moving.",
        "input_schema": {"type": "object", "additionalProperties": False, "properties": {}},
    },
]


class Arm:
    """Everything an arm does for the model, written once.

    RealArm (below) and SimArm (sim.py) only fill in the hardware methods at the bottom:
    how to read the joints and cameras, how to send a target, and how time passes.
    """

    def __init__(self, camera_names: list[str]) -> None:
        self.camera_names = camera_names
        self.cartesian = Cartesian()

    def limits(self) -> str:
        """Each joint's range, as a list for the system prompt."""
        lines = []
        for joint in ARM_JOINTS:
            low, high = self.joint_range_deg(joint)
            lines.append(f"- {joint}: {low:.0f} to {high:.0f}")
        lines.append("- gripper: 0 to 100")
        return "\n".join(lines)

    def goto(self, waypoint: dict[str, float]) -> None:
        """Send one waypoint, then wait until the arm arrives, stalls or runs out of time."""
        self.send(waypoint)
        deadline = self.now() + MOVE_TIMEOUT_S
        previous = self.positions()
        still = 0
        while self.now() < deadline:
            self.wait(POLL_S)
            current = self.positions()
            if all(abs(current[j] - v) <= ARRIVE_TOLERANCE for j, v in waypoint.items()):
                return
            moved = max(abs(current[j] - previous[j]) for j in JOINTS)
            still = still + 1 if moved < STILL_DEG else 0
            if still >= STALL_POLLS:
                return
            previous = current

    def observe(self) -> list[dict[str, Any]]:
        joints, frames = self.read()
        joints = {j: round(v, 1) for j, v in joints.items()}
        content: list[dict[str, Any]] = []
        for name, rgb in frames.items():
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            height, width = frame.shape[:2]
            if width > IMAGE_MAX_WIDTH:
                frame = cv2.resize(frame, (IMAGE_MAX_WIDTH, height * IMAGE_MAX_WIDTH // width))
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            content.append({"type": "text", "text": f"Camera: {name}"})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(jpg.tobytes()).decode(),
                    },
                }
            )
        tip = self.cartesian.pose(joints)
        content.append({"type": "text", "text": f"Gripper tip: {tip}\nJoint positions: {joints}"})
        return content

    def plan_gripper_waypoints(self, waypoints: list[dict[str, Any]]) -> list[dict[str, float]]:
        """Turn tip-position waypoints into joint waypoints, each solved from the one before."""
        joints = self.positions()
        planned = []
        for waypoint in waypoints:
            reject_unknown_fields(waypoint, GRIPPER_FIELDS)
            if "wrist_roll" in waypoint:
                joints["wrist_roll"] = float(waypoint["wrist_roll"])
            pitch = float(waypoint["pitch"]) if "pitch" in waypoint else None
            solved = self.cartesian.solve(
                joints, float(waypoint["x"]), float(waypoint["y"]), float(waypoint["z"]), pitch
            )
            joints = {**joints, **solved}
            if "gripper" in waypoint:
                joints["gripper"] = float(waypoint["gripper"])
            planned.append(dict(joints))
        return planned

    def plan_joint_waypoints(self, waypoints: list[dict[str, Any]]) -> list[dict[str, float]]:
        planned = []
        for waypoint in waypoints:
            reject_unknown_fields(waypoint, JOINTS)
            planned.append({j: float(v) for j, v in waypoint.items()})
        return planned

    def run_tool(self, name: str, tool_input: dict[str, Any]) -> list[dict[str, Any]]:
        """Run one tool call and return the observation after it."""
        if name == "look":
            return self.observe()
        planners = {
            "move_gripper_to": self.plan_gripper_waypoints,
            "move_joints": self.plan_joint_waypoints,
        }
        if name not in planners:
            raise ValueError(f"unknown tool: {name}")
        waypoints = tool_input.get("waypoints")
        if not isinstance(waypoints, list) or not waypoints:
            raise ValueError("waypoints must be a non-empty list")
        # Plan every waypoint before the first move: if any is bad, nothing moves.
        for waypoint in planners[name](waypoints):
            self.goto(waypoint)
        self.wait(SETTLE_S)
        return self.observe()

    # ---------- the hardware: RealArm and SimArm fill these in ----------

    def positions(self) -> dict[str, float]:
        """Current joint positions: degrees, gripper 0 to 100."""
        raise NotImplementedError

    def read(self) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Joint positions and one RGB frame per camera."""
        raise NotImplementedError

    def send(self, waypoint: dict[str, float]) -> None:
        """Command the joints in `waypoint` to their targets, without waiting."""
        raise NotImplementedError

    def joint_range_deg(self, joint: str) -> tuple[float, float]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    # Time is real time by default; the simulation runs on its own clock.
    def now(self) -> float:
        return time.monotonic()

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)


def reject_unknown_fields(waypoint: dict[str, Any], allowed: tuple[str, ...] | list[str]) -> None:
    # The JSON schema already says this, but models do not always follow it.
    unknown = set(waypoint) - set(allowed)
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")


class RealArm(Arm):
    """The SO-101 on the table, through LeRobot."""

    def __init__(self, port: str, robot_id: str, camera_indexes: dict[str, int], p_gain: int):
        cameras = {
            name: OpenCVCameraConfig(index_or_path=index, width=640, height=480, fps=30, warmup_s=5)
            for name, index in camera_indexes.items()
            if index >= 0
        }
        super().__init__(list(cameras))
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                max_relative_target=None,  # no step clamp: full-speed moves
                position_p_coefficient=p_gain,
                cameras=cameras,
            )
        )
        self.robot.connect()

    def positions(self) -> dict[str, float]:
        return {j: float(v) for j, v in self.robot.bus.sync_read("Present_Position").items()}

    def read(self) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        obs = self.robot.get_observation()
        joints = {j: float(obs[f"{j}.pos"]) for j in JOINTS}
        return joints, {name: obs[name] for name in self.camera_names}

    def send(self, waypoint: dict[str, float]) -> None:
        self.robot.send_action({f"{j}.pos": v for j, v in waypoint.items()})

    def joint_range_deg(self, joint: str) -> tuple[float, float]:
        # Calibration stores the range in encoder steps; LeRobot puts 0 degrees at its middle.
        bus = self.robot.bus
        cal = bus.calibration[joint]
        max_step = bus.resolution(bus.motors[joint].model) - 1
        half = (cal.range_max - cal.range_min) / 2 * 360 / max_step
        return -half, half

    def close(self) -> None:
        self.robot.disconnect()


# ---------- the "brains": one class per API provider ----------
#
# Claude and ChatGPT do the same job, but their APIs speak different formats: different names
# for a tool call, its result and an image. Each brain class hides that. It keeps the
# conversation in its own provider's format and hands run_task() the same Reply either way,
# so the agent loop below never needs to know which model it is talking to.


@dataclass
class ToolCall:
    id: str  # the provider's id for this call; its result must quote it
    name: str
    input: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    content: list[dict[str, Any]] | str  # observation blocks from Arm.observe(), or an error
    is_error: bool = False


@dataclass
class Reply:
    """One answer from the model, the same shape for every provider."""

    texts: list[str]
    tool_calls: list[ToolCall]
    stop_note: str | None = None  # set when the model stopped for an unusual reason


class ClaudeBrain:
    """Claude Fable 5.2 through Anthropic's Messages API."""

    label = "Claude"
    model = CLAUDE_MODEL

    def __init__(self, system: str, effort: str) -> None:
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.system = system
        self.effort = effort
        self.messages: list[dict[str, Any]] = []  # the whole conversation, in Anthropic's format

    def add_user(self, content: list[dict[str, Any]]) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def ask(self) -> Reply:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # another Claude model takes over if Fable declines a request
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
            system=self.system,
            tools=TOOLS,
            messages=self.messages,
        )
        self.messages.append({"role": "assistant", "content": response.content})
        content = response.content
        return Reply(
            texts=[b.text.strip() for b in content if b.type == "text" and b.text.strip()],
            tool_calls=[ToolCall(b.id, b.name, b.input) for b in content if b.type == "tool_use"],
            stop_note=None if response.stop_reason in ("end_turn", "tool_use") else response.stop_reason,
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        # Claude takes every tool result in one user message.
        self.add_user(
            [
                {
                    "type": "tool_result",
                    "tool_use_id": r.call_id,
                    "content": r.content,
                    **({"is_error": True} if r.is_error else {}),
                }
                for r in results
            ]
        )


def to_openai_content(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Arm.observe() writes Anthropic-style blocks; the Responses API names them differently."""
    parts = []
    for block in blocks:
        if block["type"] == "text":
            parts.append({"type": "input_text", "text": block["text"]})
        elif block["type"] == "image":
            source = block["source"]
            url = f"data:{source['media_type']};base64,{source['data']}"
            parts.append({"type": "input_image", "image_url": url})
    return parts


class ChatGPTBrain:
    """GPT-6.2 Astra through OpenAI's Responses API (it needs Responses for tool calling)."""

    label = "ChatGPT"
    model = CHATGPT_MODEL

    def __init__(self, system: str, effort: str) -> None:
        self.client = openai.OpenAI()  # reads OPENAI_API_KEY
        self.system = system
        self.effort = effort
        self.items: list[Any] = []  # the whole conversation, as Responses API input items
        # Same tools as Claude's, in OpenAI's wrapping. strict mode would force every field
        # to be required, but pitch, wrist_roll and gripper are optional, so it stays off.
        self.tools = [
            {
                "type": "function",
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
                "strict": False,
            }
            for tool in TOOLS
        ]

    def add_user(self, content: list[dict[str, Any]]) -> None:
        self.items.append({"role": "user", "content": to_openai_content(content)})

    def add_assistant(self, text: str) -> None:
        self.items.append({"role": "assistant", "content": text})

    def ask(self) -> Reply:
        response = self.client.responses.create(
            model=self.model,
            instructions=self.system,
            input=self.items,
            tools=self.tools,
            reasoning={"effort": self.effort},
            max_output_tokens=16000,
        )
        # Keep every output item, reasoning included: sent back next turn, it lets the model
        # pick up its own train of thought after a tool result.
        self.items.extend(response.output)
        texts, calls = [], []
        for item in response.output:
            if item.type == "message":
                texts += [p.text.strip() for p in item.content if p.type == "output_text" and p.text.strip()]
            elif item.type == "function_call":
                try:
                    arguments = json.loads(item.arguments)  # OpenAI sends arguments as a JSON string
                except json.JSONDecodeError:
                    arguments = {}  # run_tool rejects it and the model sees the error
                calls.append(ToolCall(item.call_id, item.name, arguments))
        stop_note = None
        if response.status != "completed":
            details = response.incomplete_details
            stop_note = f"{response.status}: {details.reason}" if details else response.status
        return Reply(texts, calls, stop_note)

    def add_tool_results(self, results: list[ToolResult]) -> None:
        # OpenAI takes one function_call_output item per call. It has no error flag: the
        # "Rejected..." text says it.
        for r in results:
            output = r.content if isinstance(r.content, str) else to_openai_content(r.content)
            self.items.append({"type": "function_call_output", "call_id": r.call_id, "output": output})


Brain = ClaudeBrain | ChatGPTBrain
BRAINS: dict[str, type[Brain]] = {"claude": ClaudeBrain, "chatgpt": ChatGPTBrain}


# ---------- the agent loop ----------


def run_task(
    brain: Brain,
    arm: Arm,
    task: str,
    on_text: Callable[[str], None] = lambda text: None,
    should_stop: Callable[[], bool] = lambda: False,
) -> bool:
    """Show the model the scene and the task, then let it work until it stops calling tools.

    on_text receives each piece of text the model writes (the voice script speaks it aloud);
    should_stop is checked before every tool call so a task can be cancelled midway.
    Returns False if the task was cancelled.
    """
    brain.add_user([*arm.observe(), {"type": "text", "text": task}])
    while True:
        reply = brain.ask()
        for text in reply.texts:
            print(f"\n{brain.label}: {text}")
            on_text(text)
        if not reply.tool_calls:  # no tool call means the model thinks it is done
            if reply.stop_note:
                print(f"[stopped: {reply.stop_note}]")
            return True
        if should_stop():
            # Every tool call needs a result, so answer them all with "cancelled", then close
            # the model's turn so the next task starts from a clean conversation.
            brain.add_tool_results(
                [
                    ToolResult(call.id, "Cancelled by the operator, nothing moved.", is_error=True)
                    for call in reply.tool_calls
                ]
            )
            brain.add_assistant("Stopped as the operator asked.")
            print("[cancelled by the operator]")
            return False

        results = []
        for call in reply.tool_calls:
            print(f"  -> {call.name} {call.input}")
            try:
                results.append(ToolResult(call.id, arm.run_tool(call.name, call.input)))
            except (ValueError, TypeError, AttributeError, KeyError) as error:
                print(f"     rejected: {error}")
                results.append(ToolResult(call.id, f"Rejected, nothing moved: {error}", is_error=True))
        brain.add_tool_results(results)


# ---------- startup, shared by the text app and the voice app ----------


def make_parser(description: str | None) -> argparse.ArgumentParser:
    """A command-line parser with the options every app needs to set up the arm."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=DEFAULT_PORT, help="serial port of the arm")
    parser.add_argument("--id", default=DEFAULT_ID, help="calibration id")
    parser.add_argument("--top-camera", type=int, default=0, help="OpenCV index, -1 to disable")
    parser.add_argument("--wrist-camera", type=int, default=1, help="OpenCV index, -1 to disable")
    parser.add_argument(
        "--effort", default="medium", choices=EFFORTS, help="how hard the model thinks before it answers"
    )
    parser.add_argument("--p-gain", type=int, default=16, help="motor P gain; 32 is snappier")
    parser.add_argument("--sim", action="store_true", help="drive a MuJoCo simulation instead")
    parser.add_argument("--viewer", action="store_true", help="with --sim: open a 3D window")
    return parser


def make_arm(args: argparse.Namespace) -> Arm:
    if args.sim:
        from .sim import SimArm  # imported here so the real arm does not need MuJoCo

        return SimArm(viewer=args.viewer)
    cameras = {"top": args.top_camera, "wrist": args.wrist_camera}
    return RealArm(args.port, args.id, cameras, args.p_gain)


def system_prompt(arm: Arm) -> str:
    return SYSTEM.format(limits=arm.limits(), reach=REACH_CM)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument(
        "--provider",
        default="claude",
        choices=list(BRAINS),
        help=f"which model drives the arm: claude ({CLAUDE_MODEL}) or chatgpt ({CHATGPT_MODEL})",
    )
    args = parser.parse_args()

    load_dotenv()
    arm = make_arm(args)
    brain = BRAINS[args.provider](system_prompt(arm), args.effort)
    print(f"{brain.label} ({brain.model}, effort {args.effort}) is driving the arm.")
    try:
        while True:
            task = input("\nTask (empty to quit): ").strip()
            if not task:
                break
            run_task(brain, arm, task)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        arm.close()  # torque is released here: the arm goes limp

# foundation-control-arm

A learning experiment: **an AI model controls an SO-ARM 101 robot arm**. You choose the model:

| `--provider` | Model | API |
|---|---|---|
| `claude` (default) | Claude Fable 5.2 (`claude-fable-5-2`) | Anthropic Messages API |
| `chatgpt` | GPT-6.2 Astra (`gpt-6.2-astra`) | OpenAI Responses API |

Both think at **medium** effort by default (change it with `--effort`).

You type (or say) a task like *"pick up the red cube and put it on the yellow square"*. The
model looks through the two cameras, decides where to move, and moves the arm with tool calls.
It keeps looking and correcting until the task is done.

```
you ──task──> Claude or ChatGPT ──tool call──> this program ──> SO-101 arm (or MuJoCo sim)
                     ^                                            │
                     └──── camera images + tip position + joints ─┘
```

There are two ways to talk to it:

| Command | How you talk | Who drives the arm | What it needs |
|---|---|---|---|
| `foundation-control-arm` | Type tasks in the terminal | Claude or ChatGPT (`--provider`) | Anthropic key for `claude`, OpenAI key for `chatgpt` |
| `voice-command` | Speak into the computer's mic. GPT-Live listens and speaks | Claude | Anthropic **and** OpenAI API keys |

Both commands can drive the **real arm** or a **MuJoCo simulation** (`--sim`), so you can try
everything without hardware.

---

## 1. How it works (the short lesson)

### The loop

This is a classic *agent loop*:

1. The program sends the model your task, the latest camera images (`top` and `wrist`), the
   gripper tip position and the joint angles.
2. The model answers with a **tool call**, for example "move the gripper tip to x=22, y=8, z=5".
3. The program moves the arm, waits until it gets there, takes new pictures, and sends them
   back as the **tool result**.
4. Repeat until the model stops calling tools. That means it thinks the task is finished.

### One loop, two providers

Claude and ChatGPT both understand tool calls, but their APIs use different formats:

| Idea | Anthropic (Claude) | OpenAI (ChatGPT) |
|---|---|---|
| Instructions | `system` | `instructions` |
| A tool call | `tool_use` block, input as a dict | `function_call` item, arguments as a JSON string |
| A tool result | `tool_result` block in a user message | `function_call_output` item |
| An image | `image` block with base64 `source` | `input_image` with a `data:` URL |
| Thinking effort | `output_config.effort` | `reasoning.effort` |

`__init__.py` hides this in two small classes, `ClaudeBrain` and `ChatGPTBrain`. Each keeps
the conversation in its own format and gives the agent loop (`run_task`) the same answer
shape. So the loop, the tools and the arm code are shared, and only the "wire format" differs.

### The three tools the model can use

| Tool | What it does |
|---|---|
| `move_gripper_to` | Move the gripper **tip** to a position (x, y, z in cm). The program works out the joint angles for you. This is the one the model normally uses. |
| `move_joints` | Set joint angles directly (degrees). Used when the model needs one specific joint. |
| `look` | Take fresh pictures without moving. |

Each move tool takes a list of **waypoints**, so the model can plan a whole motion
(approach → go down → close gripper → lift) in one call. That saves round trips.

### From a position to joint angles: inverse kinematics

A robot arm only understands joint angles. "Put the tip at (22, 8, 5) cm" has to be turned
into six angles. That calculation is called **inverse kinematics (IK)**. The opposite, angles
→ tip position, is **forward kinematics (FK)**.

`cartesian.py` does both, using the arm's URDF model (`so101/so101_new_calib.urdf`) and
LeRobot's `RobotKinematics` solver. It tries a few starting poses and keeps the best solution.
If no solution gets within 1.5 cm of the target, the move is refused and nothing moves.

### The coordinate frame

All positions are in **centimetres**, measured from the arm's base:

```
          +z (up)
           │
           │   +x (forward, away from the base)
           │  /
           │ /
 +y ───────●        ● = origin: on the table, right under the base's rotation axis
 (left)
```

- **z** is the tip's height above the table.
- The tip reaches about **35 cm** from the origin.
- **pitch** is how far the gripper points down: `90` = straight down (good for picking from
  above), `0` = level.
- **gripper**: `0` = closed, `100` = open.

The kinematic model is not perfect, so expect 1–2 cm of error. The AI is told to check with
the wrist camera and correct itself.

---

## 2. Requirements

**Hardware** (skip if you only want the simulation)

- 1 × SO-101 **follower** arm (Feetech STS3215 motors), connected over USB
- 2 × USB cameras: one looking down on the table (`top`), one on the wrist (`wrist`)

**Software**

- macOS or Linux, Python **3.12**
- [uv](https://docs.astral.sh/uv/) (the Python package manager this repo uses)
- A local clone of [LeRobot](https://github.com/huggingface/lerobot) **next to** this repo.
  `pyproject.toml` installs it from `../lerobot`:

  ```
  some-folder/
  ├── lerobot/              ← git clone https://github.com/huggingface/lerobot
  └── foundation-control-arm/   ← this repo
  ```

- An **Anthropic API key**, for Claude (`--provider claude`, and voice mode)
- An **OpenAI API key**, for ChatGPT (`--provider chatgpt`) and for voice mode (GPT-Live)

You only need the key of the provider you use. The voice mode needs both.

---

## 3. Install

```bash
cd foundation-control-arm
uv sync
```

`uv sync` creates `.venv/` and installs everything: `anthropic`, `lerobot[feetech,kinematics]`,
`mujoco`, `openai[realtime]`, `sounddevice` and `python-dotenv`.

Then create a `.env` file in the repo root with your keys (it is git-ignored, so it stays
private):

```bash
ANTHROPIC_API_KEY=sk-ant-...  # for --provider claude and voice-command
OPENAI_API_KEY=sk-...         # for --provider chatgpt and voice-command
```

---

## 4. Try it in simulation first (no hardware)

The simulation builds a MuJoCo scene from the same URDF that the IK uses. It has a table, three
2.5 cm cubes (red, green, blue), a yellow target square, and two virtual cameras placed like
the real ones.

```bash
# Text mode, simulated arm, Claude drives (the default)
uv run foundation-control-arm --sim

# Same, but ChatGPT drives
uv run foundation-control-arm --sim --provider chatgpt
```

You will see a prompt:

```
Task (empty to quit): put the red cube on the yellow square
```

At start it prints which model is driving, for example
`ChatGPT (gpt-6.2-astra, effort medium) is driving the arm.` Then it prints what the model
says (`Claude: ...` or `ChatGPT: ...`) and every tool call it makes
(`-> move_gripper_to {...}`). Press **Enter** on an empty line to quit.

Try the same task with both providers and compare how they work. It is a good way to learn
what each model is good at.

**Want to watch the arm move in 3D?** Add `--viewer`. On macOS, MuJoCo's window needs
`mjpython` instead of plain `python`:

```bash
# macOS
uv run mjpython -m foundation_control_arm --sim --viewer
uv run mjpython -m foundation_control_arm --sim --viewer --provider chatgpt

# Linux
uv run foundation-control-arm --sim --viewer
uv run foundation-control-arm --sim --viewer --provider chatgpt
```

---

## 5. Set up the real arm

Do these once, before the first run. The commands come from LeRobot.

### 5.1 Find the serial port

```bash
uv run lerobot-find-port
```

Unplug the arm's USB cable when it asks. It prints the port, for example
`/dev/tty.usbmodem5B901522151`. The code's default is that port. If yours is different, pass
`--port <your port>` every time.

### 5.2 Calibrate the arm

Calibration teaches the program where the middle and the ends of each joint's range are. This is
why "0 degrees" means "middle of the range" for every joint.

```bash
uv run lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=/dev/tty.usbmodem5B901522151 \
  --robot.id=humanoice_follower_arm
```

Follow the prompts: move the arm to the middle of its range, then move every joint through its
full range. The result is saved to
`~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`.

The code's default `--id` is `humanoice_follower_arm`. If you calibrate with another id, pass
`--id <your id>` when you run.

### 5.3 Find the camera numbers

```bash
uv run lerobot-find-cameras opencv
```

This lists every camera with its **index** and saves a test picture from each, so you can see
which is which. The defaults are `--top-camera 0` and `--wrist-camera 1`. If yours are swapped
or different, pass the right numbers. Use `-1` to turn a camera off.

> On macOS, the first time, your terminal will ask for **camera permission** (and microphone
> permission for voice mode). Allow it in *System Settings → Privacy & Security*.

---

## 6. Run on the real arm

> ⚠️ **Safety first.** The arm moves at **full motor speed**. There is no speed limit between
> waypoints. Keep the workspace clear, keep your hands out of the way, and be ready to pull
> the power.
>
> When the program exits (empty task, or Ctrl+C), it **turns the motor torque off and the arm
> goes limp**. If the arm is raised, it will fall. Hold it, or end with the arm in a resting
> pose.

### Text mode

```bash
uv run foundation-control-arm                       # Claude Fable 5.2 drives
uv run foundation-control-arm --provider chatgpt    # GPT-6.2 Astra drives
```

or with your own settings:

```bash
uv run foundation-control-arm --provider chatgpt --effort high \
  --port /dev/tty.usbmodemXXXX --top-camera 0 --wrist-camera 1
```

The model remembers earlier tasks in the same session, so you can say things like
*"now put it back"*. Each run uses one provider. To switch, quit and start again with
another `--provider`.

### Voice mode

```bash
uv run voice-command            # real arm
uv run voice-command --sim      # simulation
uv run mjpython -m foundation_control_arm.voice --sim --viewer   # sim + 3D window (macOS)
```

How the voice pieces fit together:

```
you --voice--> GPT-Live --"delegation"--> this program --> Claude --tools--> arm + cameras
you <--voice-- GPT-Live <--"commentary"-- this program <-- Claude's progress text
```

- **GPT-Live** is the ears and the mouth. It chats with you and decides when a request needs
  the arm.
- **Claude** is the brain and the hands. It does the robot work and narrates each step, and
  GPT-Live reads that out loud. Voice mode always uses Claude: it has no `--provider` option.
- Say **"stop"** (or cancel / halt / abort / freeze / wait) while a task runs to cancel it.
  The arm stops after its current move.
- It uses the computer's built-in mic and speaker. So the assistant does not hear itself, the
  mic is muted while it talks (half duplex). With **headphones**, add `--full-duplex` so you
  can talk over it.
- Press **Ctrl+C** to quit.

---

## 7. Command-line options

Text mode only:

| Option | Default | Meaning |
|---|---|---|
| `--provider` | `claude` | Which model drives the arm: `claude` (Claude Fable 5.2) or `chatgpt` (GPT-6.2 Astra) |

Both commands accept:

| Option | Default | Meaning |
|---|---|---|
| `--port` | `/dev/tty.usbmodem5B901522151` | Serial port of the arm |
| `--id` | `humanoice_follower_arm` | Calibration id (from step 5.2) |
| `--top-camera` | `0` | OpenCV index of the top camera, `-1` to disable |
| `--wrist-camera` | `1` | OpenCV index of the wrist camera, `-1` to disable |
| `--effort` | `medium` | How hard the model thinks: `low`, `medium`, `high`, `xhigh`. Higher is smarter but slower. Sent as `output_config.effort` to Claude and `reasoning.effort` to ChatGPT |
| `--p-gain` | `16` | Motor stiffness (P gain). `32` is snappier, lower is softer |
| `--sim` | off | Use the MuJoCo simulation instead of the real arm |
| `--viewer` | off | With `--sim`: open a 3D window (`mjpython` on macOS) |

Voice mode only:

| Option | Default | Meaning |
|---|---|---|
| `--voice` | `meridian` | GPT-Live voice: a built-in name (`meridian`, `stone`, `cinder`, ...) or a custom voice id starting with `voice_` |
| `--full-duplex` | off | Keep the mic open while the assistant talks (use headphones) |

Run any command with `--help` to see them all.

---

## 8. Project layout

```
src/foundation_control_arm/
├── __init__.py     The text app: system prompt, tool definitions, the Arm base class
│                   (moving, waiting, observing), RealArm (hardware via LeRobot),
│                   ClaudeBrain / ChatGPTBrain (one per API provider), the shared agent
│                   loop (run_task) and the startup helpers both apps use
├── __main__.py     Lets you run `python -m foundation_control_arm`
├── cartesian.py    Forward + inverse kinematics: tip position (cm) <-> joint angles (deg)
├── sim.py          SimArm: a MuJoCo stand-in, filling in the same Arm hardware methods
├── voice.py        Voice app: GPT-Live for speech, Claude for the arm
└── so101/          URDF model and STL meshes of the SO-101
```

A good order to read the code as a learner:

1. `__init__.py`: start at `main()`, then `run_task()` (the agent loop), then `Arm.run_tool()`.
   Then compare `ClaudeBrain.ask()` with `ChatGPTBrain.ask()` to see the same job done with
   two different APIs.
2. `cartesian.py`: how a tip position becomes joint angles.
3. `sim.py`: how the same `Arm` hardware methods (`send`, `wait`, `read`...) are faked
   with physics. Compare it with `RealArm` in `__init__.py`.
4. `voice.py`: how a voice front end is placed in front of the same loop.

---

## 9. Troubleshooting

| Problem | What to check |
|---|---|
| `Could not connect on port ...` | Wrong `--port`. Run `uv run lerobot-find-port` again. Is the arm powered? |
| Asks you to calibrate, or joints move strangely | The `--id` does not match a calibration file. Redo step 5.2 with the same id |
| Black or wrong camera image | Camera indexes are swapped or wrong. Run `uv run lerobot-find-cameras opencv`. On macOS, check camera permission |
| `--viewer` crashes on macOS | Use `uv run mjpython -m foundation_control_arm --sim --viewer` instead of `uv run foundation-control-arm` |
| `authentication_error` / missing API key | Check `.env` is in the repo root. It needs `ANTHROPIC_API_KEY` for `--provider claude`, `OPENAI_API_KEY` for `--provider chatgpt`, both for voice |
| `model_not_found` with `--provider chatgpt` | Your OpenAI account may not have access to `gpt-6.2-astra` yet. Check your OpenAI organisation's model access |
| `uv sync` cannot find `lerobot` | LeRobot must be cloned at `../lerobot`, next to this repo |
| The model says a point is "out of reach" | The target is beyond about 35 cm, or too far to reach while pointing straight down |
| Voice assistant hears itself and loops | Don't use `--full-duplex` without headphones |

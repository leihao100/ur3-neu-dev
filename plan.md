# Plan

Plan Status: approved

# Problem

## Current

- `ur3_inference_display.py` drives one UR3 (`192.168.0.2`) with one RS485
  gripper (custom frames) and two cameras against a single-arm Pi0.5 policy
  (`observation/state` 7-dim, `observation/image`, `observation/wrist_image`).
- Two UR3 arms are connected to the workstation:
  `192.168.0.3` via `enx6c1ff7d3c6d6` (left) and `192.168.0.2` via
  `enp129s0` (right). Left/right is assigned by comparing live joint
  positions with the `ur3-test` norm-stat means (left: 0.61 rad away, right:
  0.60 rad away; the opposite assignment is >6 rad away).
- The policy server in `openpi-fintune` serves `pi05_ur3_test_lora`
  (checkpoint `/home/yuhao/pi/ckpts/ur3-test-lora`), a bimanual ALOHA-schema
  policy.

## Problem

No client exists that feeds the bimanual policy and executes its 14-dim
actions on both arms and both grippers.

## Goal

`ur3_bimanual_inference_display.py` runs a closed loop at the dataset rate
(15 Hz): read both arms + three cameras → query the server → servo both arms
and switch both grippers, with a live camera/stats window.

Measured observations: action shape/dtype/finiteness from the real server,
per-arm |action − state|, inference latency, loop period.

# Structure

## Modules

| Module | Responsibility |
|---|---|
| `bimanual/config.py` | Static hardware, server, and control parameters as dataclasses |
| `bimanual/data_types.py` | Value types crossing module boundaries |
| `bimanual/gripper.py` | DH AG-105 gripper, Modbus RTU over RS485 |
| `bimanual/arm.py` | One UR3 arm: RTDE state/commands + its gripper + gripper state |
| `bimanual/cameras.py` | Background capture of the three cameras |
| `bimanual/policy_client.py` | ALOHA-schema adapter to the openpi websocket server |
| `bimanual/safety.py` | Per-step joint target limiting |
| `bimanual/stats.py` | Loop statistics shared between control and display |
| `bimanual/control_loop.py` | 15 Hz observe → infer → limit → command loop |
| `bimanual/display.py` | tkinter camera + stats window |
| `bimanual/terminal_view.py` | Headless stats output (`--headless`) |
| `bimanual/status_view.py` | `StatusView` protocol shared by both views |
| `bimanual/stats_format.py` | Stats text shared by both views |
| `bimanual/operator_commands.py` | Operator key requests (`r` home/park/resume) |
| `bimanual/prefetch_control_loop.py` | Chunk loop with async prefetch, alignment, blending |
| `bimanual/chunk_prefetcher.py` | Whole-chunk requests, at most one in flight |
| `bimanual/arm_pair.py` / `arm_commander.py` | Shared arm connection and per-row command application |
| `bimanual/runner.py` / `cli_args.py` | Shared process wiring and CLI options |
| `ur3_bimanual_inference_prefetch.py` | Entry point for the prefetch loop |
| `ur3_bimanual_inference_stride.py` | Entry point: prefetch loop executing every stride-th row |
| `ur3_bimanual_inference_smooth.py` | Entry point: dense sped-up playback with time-based prefetch and cross-fade |
| `ur3_bimanual_inference_approach.py` | Entry point: smooth playback slowing before predicted grasps |
| `bimanual/approach_speed.py` / `smooth_cli.py` | Grasp-approach speed schedule; shared smooth-playback CLI |
| `bimanual/wrist_depth.py` / `ur3_wrist_depth_probe.py` | Wrist D405 nearest-surface distance; live calibration probe |
| `ur3_bimanual_inference_velocity.py` / `bimanual/velocity_chunk.py` / `gripper_monitor.py` | Joint-velocity checkpoints: integration to servoJ targets, measured gripper opening |
| `bimanual/smooth_playback_loop.py` / `chunk_track.py` / `session_driver.py` | Smooth playback loop, fractional chunk cursor, shared session handling |
| `ur3_bimanual_inference_display.py` | Entry point: wiring, threads, shutdown |

## Responsibilities

- Protocol knowledge (key names, CHW layout, 224×224 resize-with-pad,
  state/action index layout `[L6, Lg, R6, Rg]`) lives only in
  `policy_client.py`.
- Hardware addresses live only in `config.py`.

## State Ownership

| State | Owner |
|---|---|
| RTDE connections, commanded gripper state (0 open / 1 closed) per arm | `UR3Arm` (`arm.py`) |
| Serial port per gripper | `DHGripper` (`gripper.py`) |
| Latest camera frames | `CameraRig` (`cameras.py`) |
| Cached action chunk + chunk index | `ActionChunkBroker` inside `BimanualPolicy` (`policy_client.py`) |
| Rolling latency/status window | `InferenceStats` (`stats.py`) |
| Stop request | `threading.Event` created in the entry point, passed explicitly |

# Interface

## Interfaces

```text
DHGripper(config: GripperSerialConfig)
  .initialize() / .close_jaw() / .open_jaw()
  .read_position() -> int / .read_grip_state() -> int / .shutdown()

UR3Arm(config: ArmConfig)
  .is_running() -> bool                    # robot mode == 7
  .read_state() -> ArmState
  .servo_to(q: np.ndarray[6], control: ControlConfig) -> None
  .set_gripper(closed: bool) -> bool       # edge-triggered, True if sent
  .shutdown() -> None

CameraRig(config: CameraConfig)            # Thread
  .latest() -> CameraFrames | None
  .stop() -> None

BimanualPolicy(server: PolicyServerConfig, action_horizon: int, prompt: str)
  .infer(state: BimanualState, frames: CameraFrames) -> BimanualAction
  .reset() -> None

JointStepLimiter(max_step_rad: float)
  .limit(q_now: np.ndarray[6], q_target: np.ndarray[6]) -> LimitResult

InferenceStats.record(sample: StatsSample) / .snapshot() -> StatsSnapshot | None
BimanualControlLoop(...).run(stop_event) -> None
CameraDisplay(...).run(stop_event) -> None    # main thread
```

## Inputs

- Server request: `{"observation.state": float32[14],
  "observation.images.cam_high" | "observation.images.cam_left_wrist" |
  "observation.images.cam_right_wrist": uint8[3,224,224], "prompt": str}`.
  `openpi-fintune/scripts/serve_policy.py` applies the training
  `RepackTransform` (minus `actions`), so requests use the LeRobot keys.
- Camera frames: RGB uint8 `[240, 320, 3]` (the training resolution).

## Outputs

- Server response `actions`: float `[10, 14]`, absolute joint targets (rad)
  for both arms, gripper channels in `[0, 1]`; the broker yields one row per
  control step.

## State Changes

- Gripper state flips only when the action's gripper channel crosses
  `gripper_threshold`; the new state is what the next observation reports.
- Robot mode ≠ 7 on either arm → policy reset, no commands sent.

# Flow

## Main Flow

1. Entry point builds `RunConfig`, starts `CameraRig`, starts
   `BimanualControlLoop` in a thread, runs `CameraDisplay` on the main thread.
2. Control loop connects `UR3Arm(left)`, `UR3Arm(right)` (each initializes
   and opens its gripper), connects `BimanualPolicy`.
3. Each 1/15 s step: both arms running? → `read_state()` ×2 →
   `CameraRig.latest()` → `BimanualPolicy.infer()` → per arm
   `JointStepLimiter.limit()` → `servo_to()` → `set_gripper()` →
   `InferenceStats.record()` → sleep to period.
4. Window close / Ctrl+C sets the stop event → loop exits →
   `servoStop`/`stopScript` and serial close on both arms → camera release.

# Code Mapping

## Modules

See Structure → Modules; every module is one file under `bimanual/` plus the
entry script at the repository root.

## Interfaces

All interfaces above are defined in the file of the module that owns them.

## State

See Structure → State Ownership.

# Implementation

## Phase 1

Phase Status: blocked

Round: 1

### Goal

Bimanual inference client package and entry script.

### Files

`bimanual/*.py`, `ur3_bimanual_inference_display.py`, `.gitignore`.

### Structures

`RunConfig`, `ArmConfig`, `GripperSerialConfig`, `CameraConfig`,
`PolicyServerConfig`, `ControlConfig`, `ArmState`, `BimanualState`,
`CameraFrames`, `BimanualAction`, `LimitResult`, `StatsSample`,
`StatsSnapshot`.

### Affected Modules

New modules only. Existing single-arm scripts are unchanged.

### Dependencies

None.

### Observation

- All modules import and compile in `.venv`.
- `BimanualPolicy.infer()` against the running `pi05_ur3_test_lora` server
  with live joint states (read-only RTDE receive): print action shape, dtype,
  finiteness, per-arm |target − state|, gripper channels, latency.
- Camera, gripper, and closed-loop motion observation require device
  permissions and robots in mode 7 (see `issues.md`).

Result: code and server-protocol observations done (`docs/bimanual_inference.md`
→ Measured Results). Blocked on ISSUE-001 for hardware observation;
ISSUE-002/003 follow from it.

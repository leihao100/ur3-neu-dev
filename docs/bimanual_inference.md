# Bimanual Inference Client

Entry points: `ur3_bimanual_inference_display.py` (blocking chunk boundaries),
`ur3_bimanual_inference_prefetch.py` (async chunk prefetch),
`ur3_bimanual_inference_stride.py` (prefetch + every stride-th row),
`ur3_bimanual_inference_smooth.py` (dense sped-up playback + smoothing),
`ur3_bimanual_inference_approach.py` (smooth playback that slows before predicted grasps),
`ur3_bimanual_inference_velocity.py` (joint-velocity checkpoints), `ur3_bimanual_reset.py`.
Package: `bimanual/`.

## Modules

| File | Responsibility | Owned state |
|---|---|---|
| `bimanual/config.py` | Hardware addresses, server, control parameters (`DEFAULT_RUN_CONFIG`) | — |
| `bimanual/data_types.py` | `ArmState`, `BimanualState`, `CameraFrames`, `ArmAction`, `BimanualAction` | — |
| `bimanual/gripper.py` | `DHGripper`: AG-105 Modbus RTU transport | serial port |
| `bimanual/arm.py` | `UR3Arm`: RTDE receive/control + gripper | RTDE connections, commanded gripper state |
| `bimanual/cameras.py` | `CameraRig` thread: three RealSense color pipelines (pyrealsense2, by serial), model + display frames | latest frames |
| `bimanual/policy_client.py` | `BimanualPolicy`: request/response schema for the server | action chunk cache |
| `bimanual/safety.py` | `JointStepLimiter`: non-finite rejection, per-step scaling, ±2π clip | — |
| `bimanual/stats.py` | `InferenceStats`: rolling loop/inference timing | stats window |
| `bimanual/control_loop.py` | `BimanualControlLoop`: step loop, server request blocks on each replan step | — |
| `bimanual/prefetch_control_loop.py` | `PrefetchControlLoop`: chunk loop with async prefetch, alignment, blending | chunk / stall counters |
| `bimanual/chunk_prefetcher.py` | `ChunkPrefetcher`: whole-chunk requests, ≤ 1 in flight | websocket, in-flight thread |
| `bimanual/arm_pair.py` | `ArmPair`: ordered connect, combined state read, shutdown | both `UR3Arm`s |
| `bimanual/arm_commander.py` | `ArmCommander`: limiter + servo + gripper per row; `go_home` | — |
| `bimanual/runner.py` | `run()`: view → cameras → control thread → ordered shutdown | stop event |
| `bimanual/cli_args.py` | `--headless`, `--control-hz`, `--replan-steps` | — |
| `bimanual/status_view.py` | `StatusView` protocol for the main-thread view | — |
| `bimanual/display.py` | `CameraDisplay`: tkinter window; creates the Tk root on construction | — |
| `bimanual/terminal_view.py` | `TerminalStatsView`: `--headless`, prints stats once per second | — |
| `bimanual/stats_format.py` | `format_snapshot`: stats text shared by both views | — |
| `bimanual/operator_commands.py` | `OperatorCommands`: key requests from the view to the control loop | pending home toggle |

## Cameras

`CameraConfig` holds RealSense serials; `CameraRig` starts one color-only
pyrealsense2 pipeline per camera (640×480 BGR8 @ 30 fps), converts to RGB,
and resizes to 320×240 (model) and 480×360 (display tile).

| Role | Camera | Serial | Content (2026-10-19) |
|---|---|---|---|
| `cam_high` | D435i | 243222075565 | top view of the table and both grippers |
| `cam_left_wrist` | D405 | 261122276163 | green box below the left gripper |
| `cam_right_wrist` | D405 | 261122275392 | pink cube below the right gripper |

Observed 2026-10-19: `wait_ready` true after 0.61 s; model frames updated
at 30.3 Hz over 3 s; all three `(240, 320, 3)` uint8. The D405 color image
comes from its stereo module; it differs in field of view and color from
the SONix wrist cameras used to record `ur3-test`.

## Server Protocol (`pi05_ur3_test_lora`)

`openpi-fintune/scripts/serve_policy.py` applies the training
`RepackTransform` (without `actions`) before `AlohaInputs`, so requests use
the LeRobot dataset keys:

| Key | Value |
|---|---|
| `observation.state` | float32 `[14]` = `[L joints 6, L gripper, R joints 6, R gripper]` |
| `observation.images.cam_high` | uint8 `[3, 224, 224]` |
| `observation.images.cam_left_wrist` | uint8 `[3, 224, 224]` |
| `observation.images.cam_right_wrist` | uint8 `[3, 224, 224]` |
| `prompt` | `"pick up the red cube and place it on the white plate"` |

- Images must be CHW: `AlohaInputs` rearranges `c h w -> h w c`
  unconditionally.
- Frames are resized to 320×240 (training resolution), then
  resize-with-pad to 224×224 on the client.
- Response `actions`: `[10, 14]`, absolute joint targets (rad)
  (`AbsoluteActions` undoes the training deltas); gripper channels are
  absolute, binary in the data (1 = closed). `adapt_to_pi=False`: no joint
  flips or gripper remapping.
- Control rate 15 Hz = dataset fps; `ActionChunkBroker` executes all 10 rows
  before the next request.

## Training Data Facts (`ur3-test`, from checkpoint `norm_stats.json`)

- Only the left arm performs the task; right-arm action deltas have
  std 0, so the policy holds the right arm in place.
- Gripper state/action channels take values 0 and 1.

## Gripper (DH AG-105, Modbus RTU)

Slave 1, 115200 8N1. Function 0x06 write / 0x03 read. Source: DH
"AG系列操作说明书_MODBUS_v2.6" (covers AG-105-145), shipped in
https://github.com/han-xudong/pyDHgripper `docs/`.

| Register | Meaning |
|---|---|
| `0x0100` | write `0x01`: one-direction init using the saved stroke; `0xA5`: full close→open recalibration (needed after a fingertip change, then save) |
| `0x0101` | force, 20–100 %; jaw speed follows force (no speed register in Modbus mode) |
| `0x0103` | target position, 0–1000 ‰ (1000 = open) |
| `0x0200` | init state (0 not initialized, 1 done, 2 initializing) |
| `0x0201` | grip state (0 moving, 1 reached, 2 caught, 3 dropped) |
| `0x0202` | current position |

The client sends binary open (1000) / close (0) on threshold crossings
(0.5) and reports the commanded state as the observation.

## Measured Results

2026-10-08, `.venv` client, server `pi05_ur3_test_lora` on the local RTX
5090, live joint states via read-only RTDE receive, random 240×320 images,
12 steps:

| Observation | Value |
|---|---|
| First request latency (server JIT) | 11 940 ms |
| Later chunk request latency | 65.9 ms |
| In-chunk step latency | 1.5–3.4 ms |
| Action row shape / finiteness | 14 / all finite |
| max \|left target − state\| | 0.0125–0.0282 rad |
| max \|right target − state\| | ≤ 0.0001 rad |
| Gripper channels (L / R) | 0.06–0.10 / −0.003–0.019 |

`DHGripper` CRC reproduces every example frame in the DH AG manuals:
init `…00 01 49 F6`, recalibrate `…00 A5 48 4D`, 30 % force `…00 1E 59 FE`,
500 ‰ position `…01 F4 78 21`, read position `…02 02 00 01 24 72`, read
init state `…02 00 00 01 85 B2`.

`pyDHgripper` (`AG95` class) uses the same registers and CRC; it
recalibrates with `0xA5` on every construction and writes `0x0104` as
speed, a register absent from the AG Modbus map. The client uses its own
`DHGripper` with `0x01` init.

2026-10-08, hardware (read-only):

| Observation | Value |
|---|---|
| `CameraRig` frames (all three) | `(240, 320, 3)` RGB |
| `cam_high` content | top view: both grippers, plate, red cube |
| `cam_left_wrist` (`usb-0:4`) content | cube and plate below the left gripper |
| `cam_right_wrist` (`usb-0:5`) content | background below the idle right gripper |
| Gripper registers, both ports | `0x0200`=1, `0x0202`=500, `0x0201`=1 |

Gripper ports, verified by commanding motion: `BG0323G5` = left,
`BG04GZCT` = right. After `0x01` initialization the jaw reports position
1000 (open; initialization direction 0).

Not observed: servo motion, the tkinter window (see `issues.md`).

## Rates

| Option | Default | Meaning |
|---|---|---|
| `--control-hz` | 15 | Loop rate; one action row per step. Rows are 1/15 s of the demonstration, so another rate replays motion proportionally faster/slower. |
| `--replan-steps` | 10 | Rows executed per server request (1–10, `MODEL_ACTION_HORIZON` = 10). Inference rate = control_hz / replan_steps. |

The joint limit is a speed (`max_joint_speed_rad_s` = 0.75); the per-step
limit is that divided by `control_hz` (0.05 rad at 15 Hz). A server round
trip (~66 ms measured) blocks the loop on each replan step.

Observed: `--replan-steps 4` against the live server → requests on steps
0, 4, 8 (`I...I...I...`); invalid values (`replan_steps` 0 or 11,
`control_hz` 0) raise `ValueError` at config construction.

## Async Prefetch (`ur3_bimanual_inference_prefetch.py`)

Follows `_run_inference_loop` in https://github.com/leihao100/g1-client
`openpi/main.py`.

Per chunk: execute rows `start_idx .. start_idx + replan_steps`; when
`--prefetch-lead` rows remain, read a fresh state + frames on the control
thread and send the request on a background thread (`ChunkPrefetcher`,
at most one in flight; the websocket is never used by two threads). At the
chunk end, `join()` and adopt the new chunk:

- Alignment (default on, `--no-chunk-align`): `start_idx` = rows executed
  after the observation snapshot (`n − 1 − i`, i.e. `prefetch_lead − 1`).
- Blending (`--blend-steps`, default 2): row `i < blend_steps` of an adopted
  chunk is `(1 − α)·last_cmd + α·row`, `α = (i+1)/(blend_steps+1)`. The
  session's first chunk is not blended (the reference blends its second
  row against its first).
- Stall: `join()` blocked > 5 ms. Status shows `wait=` (last boundary) and
  `stalls=k/N`.
- `r`, mode loss, or stop: the in-flight request is joined and dropped;
  the next session starts with a blocking first chunk.

Observed (stub arms/cameras, tagged rows `100·chunk + row`):

| Case | Executed rows |
|---|---|
| lead 2, blend 2, align | `0…9, 39.67, 81.22, 103…109, …` (skip 1, blended 2) |
| lead 2, blend 0, no align | `0…9, 100…109, 200…` |
| replan 5, lead 3 | `0…4, 102…106, 202…206` (skip 2) |
| latency 300 ms, lead 2 | stalls 2/2 |
| latency 50 ms, lead 2 | stalls 0/3 |
| `r` with a request in flight | session ends `home` |

Observed (live `pi05_ur3_test_lora` server, synthetic inputs, 5 requests each):

| Overlap before `join()` | Latency mean | Join wait mean / max |
|---|---|---|
| 2 steps (133 ms) | 72 ms | 0.0 / 0.0 ms |
| 1 step (67 ms) | 72 ms | 4.4 / 5.6 ms |
| 0 | 71 ms | 69.8 / 70.5 ms |

Not observed: the prefetch loop on the robots.

## Strided Execution (`ur3_bimanual_inference_stride.py`)

`PrefetchConfig.stride` (default 1 = prefetch script): each received chunk
is subsampled to `actions[::stride]` before execution, so at the same
`control_hz` the motion runs `stride`× faster. Prefetch lead, blending,
`replan_steps`, and alignment count executed (strided) steps; a delay of
`k` executed steps is `k·stride` original rows = index `k` of the strided
chunk. Strided horizon = `ceil(MODEL_ACTION_HORIZON / stride)`.

Each step's joint delta grows by `stride`, so the joint speed cap defaults
to `0.75 rad/s × stride` (override: `--max-joint-speed`); without that the
limiter would scale every step back. Default `--stride 2`.

Observed (stub arms/cameras, tagged rows `100·chunk + row`, lead 2):

| Case | Executed rows |
|---|---|
| H 10, stride 3, blend 0 | `0, 3, 6, 9, 103, 106, 109, 203, …` |
| H 10, stride 3, blend 1 | `0, 3, 6, 9, 56, 106, 109, …` |
| H 30 (simulated), stride 3 | `0, 3, …, 27, 103, 106, …, 127` |
| H 10, stride 1 | identical to the prefetch script |

Validation: `stride` 1..H−1; `prefetch_lead` 1..min(replan_steps, strided
horizon); `blend_steps` < strided horizon. A 30-step model needs
`MODEL_ACTION_HORIZON = 30`; `ChunkPrefetcher` raises on a chunk of another
length. Not observed on the robots.

## Models

| Served config | Checkpoint | `action_horizon` | Norm stats | Client option |
|---|---|---|---|---|
| `pi05_ur3_test_lora` | `<ckpts>/ur3-test-lora` | 10 | `assets/ur3-test` | `--model-horizon 10` (default) |
| `pi05_ur3_test_lora_h32` | `<ckpts>/ur3-test-32` (HF `LGG100/ur3-test-32`, step 3999) | 32 (≈2.1 s at 15 Hz) | `assets/ur3-test-clean` | `--model-horizon 32` |
| `pi05_optical_bench_lora_h32` | `<ckpts>/pi05_optical_bench_lora_h32` (HF `LGG100/pi05_optical_bench_lora_h32`) | 32 | `assets/optical-bench-cleaned` | `--model-horizon 32 --prompt "pull the metal rod out of the post holder and place it in the white box"` |

Task prompts (training `task` strings; `--prompt`, default the first):

| Config | Prompt | Acting arm |
|---|---|---|
| `pi05_ur3_test_lora`, `pi05_ur3_test_lora_h32` | `pick up the red cube and place it on the white plate` | left (right never moves) |
| `pi05_optical_bench_lora_h32` | `pull the metal rod out of the post holder and place it in the white box` | right (left joints constant at `HOME_JOINTS_LEFT`, std 0; left gripper state mean 0.67) |

`pi05_optical_bench_lora_h32` norm stats: right-arm joint ranges are wide
(q01..q99, e.g. right wrist_1 −4.41..−0.30 rad); per-chunk action deltas up
to ~1.7 rad (q99). Cleaning: episodes start at the first right-arm motion
after gripper initialization and end at the first right-gripper release.

Observed 2026-10-15, `pi05_optical_bench_lora_h32` served on port 8001,
both arms at their `home_joints` (read-only RTDE receive), optical prompt:
20/20 files match Hub sizes; norm stats `assets/optical-bench-cleaned`
loaded; first chunk (32, 14) in 9547 ms, finite; prefetch ×5 latency
70–79 ms, join wait 0 ms; left targets equal the left state (0.0 rad).
Right arm, first row vs state / largest in-chunk row-to-row change:
random images A 0.270 rad (elbow) / 0.0148 rad; B 0.212 / 0.0089;
black images 0.303 / 0.0837 rad (1.25 rad/s at x1). The first row of a
chunk lies 0.2–0.3 rad from the measured right-arm state, so the first
commands of a session are scaled by the joint limiter. Images were
synthetic; behavior on real frames not observed.

Both use `LeRobotAlohaDataConfig` with `adapt_to_pi=False` and the same
repack keys, so the request schema is identical. `pi05_ur3_test_lora_h32`
was added to `openpi-fintune/src/openpi/training/config.py` from the
checkpoint's bundled `code/training/config.py`. `ChunkPrefetcher` raises if
the returned chunk length differs from `--model-horizon`; `replan_steps`
defaults to `--model-horizon`.

Observed 2026-10-13, `pi05_ur3_test_lora_h32` served on port 8001 (local
RTX 5090), live joint states via read-only RTDE receive, random 240×320
images, `ChunkPrefetcher(model_horizon=32)`:

| Observation | Value |
|---|---|
| Download | 23/23 files match Hub sizes; bundled `aloha_policy.py` identical to local |
| Norm stats loaded | `assets/ur3-test-clean` |
| First chunk (JIT) | shape (32, 14), 9871 ms, finite |
| Prefetch ×5, 2-step overlap | latency 66–72 ms, join wait 0.0 ms |
| max \|left target − state\| over rows 0, 3, …, 30 | 0.033–0.118 rad (random images) |
| max \|right target − state\| | 0.0003 rad |
| Max per-step left joint change | stride 1: 0.051 rad (0.76 rad/s); stride 3: 0.108 rad (1.62 rad/s) |
| `ChunkPrefetcher(model_horizon=10)` on this server | raises "server returned chunk shape (32, 14), expected (10, 14)" |

Observed (stubs, tagged rows, lead 2): H 32, stride 3, replan 11 →
`0, 3, …, 30, 103, 106, …`; H 32, stride 3, replan 5 →
`0, 3, …, 12, 103, …, 115, 203, …`.

## Smooth Sped-up Playback (`ur3_bimanual_inference_smooth.py`)

`SmoothPlaybackLoop` (`bimanual/smooth_playback_loop.py`), `ChunkTrack`
(`bimanual/chunk_track.py`), session handling shared with the prefetch loop
in `bimanual/session_driver.py`.

- Rows are consumed at `15 × speed` rows/s; servoJ runs at `--servo-hz`
  (default 60). Each command is the chunk at a fractional cursor (linear
  interpolation). `--speed 4 --servo-hz 60` plays every row once, so a 4×
  speed-up skips no planned rows (stride 4 at 15 Hz skips 3 of 4).
- Prefetch, alignment, blending are in seconds: request when
  `--prefetch-lead-s` (0.15) of playback remains; new chunk starts at row
  `(switch − observation time) × row_rate`; for `--blend-s` (0.2) the command
  is a cosine cross-fade from the old chunk — which keeps advancing, and is
  extrapolated at its final joint velocity past its last row — into the new one.
- The joint limit caps the commanded trajectory's velocity: each target is
  limited against the previous command (`ArmCommander(limit_from_last_command=True)`,
  reset at session start, where the first command is limited against the
  measured joints). Limiting against measured joints throttled playback: servo
  tracking lag (≈ lookahead × velocity, ~0.15 rad at 1.5 rad/s) exceeds the
  per-command limit at 60 Hz (2.0/60 = 0.033 rad). The cursor advances by
  wall-clock time × row rate. Status shows `scaled=` (share of commands scaled).
- servoJ time and the per-command joint limit use `servo_hz`. Default joint
  speed cap `min(0.75 × speed, 2.0)` rad/s (UR3 base/shoulder/elbow limit
  3.14 rad/s); `--max-joint-speed` overrides. `--servo-lookahead` sets the
  servoJ lookahead.

Observed (stub arms, fake server: chunk rows sampled from
`0.3·sin(0.5τ)` with an alternating ±0.01 rad per-chunk offset, demo time τ
in joint 1, 70 ms latency, H 32, 4 s real time):

| Variant | Max offset jump per command | Progress ratio min / max (1 = continuous) |
|---|---|---|
| stride 4 @ 15 Hz, blend 2 steps | 0.0096 rad | 0.08 / 1.39 |
| x4 @ 60 Hz, blend 0.2 s | 0.0030 rad | 1.00 / 1.14 |
| x4 @ 60 Hz, blend 0.3 s | 0.0026 rad | 1.00 / 1.09 |
| x4 @ 60 Hz, blend off | 0.0200 rad | 1.00 / 2.09 |
| x4 @ 60 Hz, no align | 0.0027 rad | −0.18 / 1.00 |
| x4 @ 120 Hz | 0.0015 rad | 1.00 / 1.16 |

Tracking-lag simulation (actual joints follow the command with a 0.1 s
first-order lag; the fake policy observes the lagged joints; trajectory
`0.6·sin(0.8τ)`, peak 1.92 rad/s at x4; cap 2.0 rad/s; 5 s):

| Variant | Demo progress (target x4) | Actual joint-0 speed p95 |
|---|---|---|
| stride 4 @ 15 Hz, limit vs measured | x2.67 | 1.33 rad/s |
| x4 @ 60 Hz, limit vs measured | x1.45 | 0.33 rad/s |
| x4 @ 60 Hz, limit vs last command | x3.37 | 1.73 rad/s |

The remaining gap to x4 comes from each chunk being planned from the lagged
measured state.

No stalls in any variant. Before extrapolating past the last row, the old
chunk froze during the cross-fade (progress min 0.00). Session driver:
HOME → `go_home` → parked until `r` → new session; NOT_RUNNING / STOP
handled. Not observed on the robots.

## Joint-Velocity Checkpoint (`ur3_bimanual_inference_velocity.py`)

`pi05_ur3_pick_place_dual_lora` (HF `LGG100/ur3_pick_place_dual_lora_v1`,
`checkpoints/9999`, norm stats `assets/UR3-pick-and-place-lerobot-v2.1`;
data `JingwuLuo/UR3-pick-and-place` recorded 2026-10-21, 41 cleaned
episodes, 27 prompts, 30 fps). Same request keys as the other configs;
`use_delta_joint_actions=False`, `adapt_to_pi=False`.

| Channel | Meaning |
|---|---|
| state joints | rad |
| state gripper | measured opening = `0x0202` / 1000 (0.5 = open command; 0.28–0.33 holding the block) |
| action joints | speedJ joint velocity, rad/s (recording: `speedj_accel` 6.0, `max_joint_vel` 2.5, 30 Hz) |
| action gripper | 0 open / 1 closed |
| images | `cam_high` 320×240 (D435i), wrists 424×240 (D405) |

Left joints are constant in the data (q99 − q01 = 1e-3 rad, no clipping in
quantile normalization) at `LEFT_REST_JOINTS` = (−1.65807, −1.61746,
−1.39154, −1.70343, 1.57078, 3.05436), 0.084 rad from the default left
`home_joints`.

Client (`SmoothPlaybackConfig`: `action_mode="velocity"`, `dataset_fps=30`,
`observe_gripper_opening=True`, `left_rest_tolerance_rad=0.0005`): each
adopted chunk is integrated by `integrate_velocity_chunk`
(`bimanual/velocity_chunk.py`) from the last commanded joints at the
(fractional) start row and played with servoJ, so a stopped loop holds
position instead of keeping a speedJ velocity (speedJ + ur_rtde watchdog was
not used: the watchdog would stop the control script during the blocking
first inference and moveJ homing). `GripperOpeningMonitor`
(`bimanual/gripper_monitor.py`) polls both openings at 15 Hz (DHGripper
transactions are serialized by a lock). A session whose left joints are off
the rest pose returns `SessionEnd.NEEDS_HOME`: nothing moves until `r`
homes both arms (left to `LEFT_REST_JOINTS`), then `r` starts. Default joint
speed cap 2.5 rad/s; `--speed` scales playback (0.5 = half speed).

Observed 2026-10-26: 20 downloaded files pass `SHA256SUMS`; served on port
8001, metadata `{'action_semantics': 'joint_velocity_rad_s', 'gripper_command':
'0=open,1=closed'}`; synthetic inputs (random images, grippers 0.5, right at
home): chunk (32, 14), first 9949 ms, then 72–77 ms, finite; left velocities
≤ 0.001 rad/s; right |velocity| ≤ 0.90 rad/s, chunk displacement ≤ 0.13 rad.
Left at the default home (0.084 rad off): right displacement up to 0.715 rad
per chunk. Left gripper command 0.02–0.99 with random images.

Loop simulation (lagged arm, fake chunks R0 = 0.25/0.35 rad/s alternating,
30 fps, servo 60 Hz): commanded R0 velocity median 0.251 rad/s at x1 and
0.125 at x0.5; max step 6.66 mrad per command at x1; left commands at the
rest pose (4e-16 rad); observation grippers 0.5/0.5; started 0.084 rad off
rest → no commands and no inference until `r` (go_home once), second `r` →
session runs.

Hardware 2026-10-26: a session ran 10 chunk switches (0 stalled); the
following `r` raised "[Arm left] moveJ to home failed". Read afterwards: both
arms mode 7, safety NORMAL, runtime state 1, left 0.0002 rad from the rest
pose. `move_home` then called `speedStop()` before `servoStop()` (left over
from a speedJ design that was not used); it now calls only `servoStop()`
before `moveJ`, as before, and a failed moveJ reports robot mode, safety
mode, runtime state, control-script state, and the distance to home. Whether
`speedStop()` caused the failure is not confirmed.

## Approach Slowdown (`ur3_bimanual_inference_approach.py`)

`SmoothPlaybackLoop(..., approach=ApproachSlowdownConfig)` with
`GraspApproachSpeed` (`bimanual/approach_speed.py`). Each tick: rows from the
cursor to the first row of the current chunk whose gripper channel exceeds
the threshold, over arms whose gripper is open (min over arms); target speed
`--speed` at ≥ `--slow-start-rows` (24), `--slow-speed` (1.0) at ≤
`--slow-full-rows` (8), linear between; the speed multiple moves toward the
target at ≤ `--speed-slew` (6/s). Alignment uses rows played since the
observation (`rows_since_obs`), identical to time × rate at constant speed.
CLI shared with the smooth script via `bimanual/smooth_cli.py`.

Visibility limit: a chunk predicts `model_horizon` rows after its
observation, and a new chunk starts about `prefetch_lead_s × row_rate` rows
in (9 at x4), so the close is visible only 0–22 rows ahead with 32-row
replanning. The script therefore defaults to `--replan-rows 16`.

Simulation (lagged arm model, close at demo τ = 4.0 s = row 60, x4, 60 Hz,
grasp wait off; played speed = demo-s per wall-s, hold samples excluded):

| Replan rows | Window | Slew | > 30 rows | 10–20 rows | < 6 rows | at close | time to grasp |
|---|---|---|---|---|---|---|---|
| 32 | no slowdown | – | x4.00 | x3.99 | x2.80 | x3.95 | 1.15 s |
| 32 | 24/8 | 6 | x4.00 | x4.00 | x2.33 | x2.28 | 1.21 s |
| 32 | 24/8 | 15 | x4.00 | x4.00 | x1.00 | x1.00 | 1.54 s |
| 16 | 24/8 | 6 | x3.96 | x2.46 | x1.00 | x1.00 | 1.67 s |
| 16 | 24/8 | 15 | x3.98 | x1.72 | x1.00 | x1.00 | 1.85 s |
| 16 | 16/6 | 6 | x3.99 | x2.91 | x2.36 | x2.48 | 1.22 s |

Full flow with grasp wait (defaults): far x3.98, < 6 rows x1.00, hold
until "object caught", after replan median x3.36 (ramping back to x4).
Smooth script without slowdown after the alignment change: far x4.00,
moving-speed min x1.42 (unchanged). Not observed on the robots.

## Wrist Depth Slowdown

`WristDepthConfig` (`CameraConfig.wrist_depth`, off by default; the approach
script turns it on): both wrist D405s also stream depth (640×480 z16 @ 30 fps,
scale 0.0001 m/unit). `WristDepthEstimator` (`bimanual/wrist_depth.py`): ROI
x 0.38–0.62, y 0.30–0.80 of the image (between and below the fingertips);
distance = 10th percentile of valid ROI depth; fewer than 30 % valid pixels →
no reading. `CameraRig.latest_wrist_depth()` returns both readings and a
timestamp; the display draws the ROI and `d=…cm` on the wrist tiles.

`GraspApproachSpeed.depth_target_speed`: per arm whose gripper is open, full
speed at ≥ `--depth-far-m` (0.30), `--slow-speed` at ≤ `--depth-near-m`
(0.20), linear between; a missing, invalid, or > 0.2 s old reading counts as
near. The target is the minimum over open arms; closed arms are ignored (the
held object sits in front of the camera). With both sources enabled the
slower target wins, then the slew limit applies. `--no-depth-slowdown`,
`--no-model-slowdown`. `ur3_wrist_depth_probe.py` prints both distances live
(cameras only) for threshold calibration.

Measured 2026-10-19 (cameras only): fingers occupy x 0.22–0.39 / 0.65–0.84,
y < 0.33 at 7–17 cm depth; ROI distance left 34.8 cm (table), right 18.3 cm
(sheet), 91–99 % valid; readings update at 30.5 Hz with depth on; the probe
exits 1.8 s after SIGINT.

Target speed checks: both 40 cm → x4.00; left 25 cm → x2.50; left 18 cm →
x1.00; left 18 cm with left closed → x4.00; invalid / 0.5 s old / no
reading → x1.00; both closed → x4.00.

Loop simulation (fake left distance 15 cm at the close, +10 cm per demo
second before it; replan 16):

| Sources | ≥ 30 cm | 25–30 cm | 20–25 cm | < 20 cm | at close | time to grasp |
|---|---|---|---|---|---|---|
| depth only | x3.78 | x3.14 | x1.83 | x1.00 | x1.00 | 1.79 s |
| model only | x3.78 | x3.70 | x2.29 | x1.00 | x1.00 | 1.67 s |
| depth + model | x3.78 | x3.15 | x1.83 | x1.00 | x1.00 | 1.79 s |

Thresholds 0.30 / 0.20 m are estimates from the finger geometry; not
calibrated against real grasps (see `issues.md`).

Camera start recovery: on 2026-10-19 the left wrist D405 (261122276163)
answered `VIDIOC_S_FMT` with EIO on every start (5/5) after a probe process
had been ended with SIGTERM while streaming (the probe did not handle
SIGTERM then). `device.hardware_reset()` brought it back in 3.0 s (USB 3.2),
then 3/3 starts succeeded. `CameraRig._start` now does one hardware reset and
one retry on an "Input/output error"; the views and the probe treat SIGTERM
like Ctrl+C (probe exits 0.9 s after SIGTERM and the rig restarts in 0.7 s).
A SIGKILL during streaming did not reproduce the EIO state, so the automatic
reset path has not run yet.

## Grasp Wait

All three inference loops. When `ArmCommander` sends a gripper close
(`take_close_events()`), `GraspWaiter` (`bimanual/grasp_wait.py`) holds both
arms by re-sending the joints measured at that moment at the loop's command
rate, waits at least `grasp_min_wait_s` (0.3 s; `0x0201` still shows the
previous state right after a command), then until `0x0201` ≠ 0 (moving), at
most `--grasp-timeout-s` (2.0 s). It prints the settled state (reached /
object caught / dropped) and the time. Afterwards the chunk loops end the
session with `SessionEnd.REPLAN` (in-flight request dropped, new blocking
chunk from the post-grasp observation); the step loop calls
`policy.reset()`. A failed `0x0201` read is logged and counts as still
moving. `--no-grasp-wait` disables it. Reference: the teleop waits a fixed
`GRIPPER_CLOSE_WAIT_S` = 1.0 s (estimated, not measured) before its preset move.

Observed (stub arms; grip state 1 for 0.1 s, 0 until 0.6 s, then 2; chunk
closes the left gripper at row 10):

| Case | Hold | Blocking requests |
|---|---|---|
| smooth x4 @ 60 Hz | 0.60 s, 37 hold commands, "object caught after 0.60 s" | 2 (start + replan) |
| prefetch @ 15 Hz | 0.60 s, 10 hold commands | 2 |
| grip state never settles | 2.01 s, "timeout 2.0 s" | 2 |
| `--no-grasp-wait` | none | 1 |

Not observed on the robots: the real AG-105 close duration and its
`0x0201` sequence during a close.

## Home / Park (`r`)

Mirrors the teleop home in `jingwu-ur/UR3/UR3-Whole_Process/ros2_ws/src/vr_teleop/widowx_vr_teleop/dual_ur3_vr_teleop_with_rotate.py`
(`_do_home_left/right`: stop motion → blocking `moveJ(home, 0.3, 0.5)` →
parked until the same button is pressed again).

- Home poses (`ArmConfig.home_joints`) are that pipeline's
  `HOME_JOINTS_LEFT/RIGHT`. The live joints read on 2026-10-08 matched them
  within 0.003 rad, and they are near the `ur3-test` state means.
- `r` while running: `policy.reset()` → both grippers open → left then right
  `servoStop` + `moveJ` home → parked (no inference, no servo commands).
- `r` while parked: `policy.reset()` → inference resumes.
- Input: window view binds `<KeyPress-r>` (window needs focus);
  `--headless` reads stdin in cbreak mode (needs a terminal).
- Gripper "open" is 500 ‰ (`GripperSerialConfig.open_position`), the
  pipeline's `DH_POS_OPEN`, so wrist images match the recorded finger spread.

Observed with stub arms/policy/cameras: running → 4 infers / 0.3 s; after
`r`: `policy.reset`, open ×2, home left, home right, then 0 infers and 0
servo commands while parked; after second `r`: `policy.reset` and
inference resumes. Pseudo-terminal test: keys `x`, `r`, `R` → 2 home
requests. Not observed: `moveJ` on hardware, the Tk key binding.

## Reset Script

`ur3_bimanual_reset.py`: prints per-joint `home − current` for both arms
(read-only RTDE receive), waits for Enter, then constructs both `UR3Arm`s
(mode-7 check, gripper init + open to 500 ‰) and moves left then right home
with the same `moveJ` parameters as `r`. Since 2026-11-11 its home is
`pick3d/home_<arm>.json` (`scripts/ur3_real.sh sethome` in agent-harness),
falling back to `ArmConfig.home_joints`; the teleop / policy `r` home is
unchanged. Observed 2026-10-08 up to the
prompt (no motion): left max |Δ| 20.4°, right 0.7°, both mode 7.

## Startup Order

Each step must succeed before the next touches more hardware:

1. View (Tk root for the window view): no `$DISPLAY` → `TclError`.
2. `CameraRig.wait_ready(10 s)`: all three cameras deliver a frame, else
   exit with "robots not touched".
3. `BimanualPolicy`: websocket connect to the server.
4. Per arm: robot mode must be 7, then RTDE control, then gripper
   initialization and open.
5. Loop; a dead camera thread raises and stops the loop. On
shutdown the main thread joins the control thread without a timeout, so
`servoStop`/`stopScript` and serial close finish before the interpreter
exits.

## Running

```bash
# server
cd openpi-fintune
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_ur3_test_lora --policy.dir=<ckpts>/ur3-test-lora
# client (both arms in RUNNING mode, Remote Control on)
cd ur3-neu-dev
.venv/bin/python ur3_bimanual_inference_display.py             # window, needs $DISPLAY
.venv/bin/python ur3_bimanual_inference_display.py --headless  # terminal stats only
```

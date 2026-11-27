# ISSUE-004

Status: Open

Area: safety

## Observation

`ur3_inference_display.py` imports `safe_filter_local.UR3SafetyFilter`,
which is not in this repository or anywhere under `/home/yuhao`. The
bimanual client uses `JointStepLimiter` instead (non-finite rejection,
per-step scaling to 0.05 rad, ±2π clip); it has no workspace, velocity, or
collision checks.

## Impact

Self-collision between the two arms or table collision is not prevented in
software.

## Evidence

`find /home/yuhao -name "safe_filter_local*"` → no result.

## Hypotheses

## Next Experiment

Locate `safe_filter_local.py` on the original lab machine and decide
whether its checks apply to the bimanual setup.

## Resolution

# ISSUE-006

Status: Open

Area: environment / shared hardware

## Observation

User `jingwu` runs a dual-UR3 VR teleop and recording pipeline on the same
hardware (`run_webxr_teleop.sh`: `run_teleimager_server.py --rs`,
`dual_ur3_vr_teleop_with_rotate`, `data_recorder`). While it ran, every
camera returned `EBUSY` on `VIDIOC_S_FMT`, and `CameraRig` raised
`cannot open …`. After it exited, all three cameras opened and read.

## Impact

The bimanual client and that pipeline cannot run at the same time: cameras
are exclusive, and both drive the same two UR3s over RTDE.

## Evidence

`OPENCV_LOG_LEVEL=DEBUG`: `ioctl(VIDIOC_S_FMT) => -1 errno=16 (Device or
resource busy)` on `/dev/video0`, `/dev/video2`, `/dev/video8`;
`ps -u jingwu` listed the pipeline (running ~21 h); after it exited, all
three devices opened and read.

## Hypotheses

## Next Experiment

Before each run: `ps -u jingwu -o pid,args | grep -E "teleimager|dual_ur3|teleop|ros2"`
must be empty, and `ss -tn | grep ':30004'` must show no connection.

2026-10-13: `dual_ur3_eef_v3_teleop` (`run_webxr_teleop.sh --no-arm --no-record`)
held two `:30004` connections per arm; `RTDEControlInterface` on the left
arm raised "One of the RTDE input registers are already in use". Cameras
opened (no camera server in that launch). `UR3Arm` now reports this case
as another RTDE control client.

## Resolution

# ISSUE-007

Status: Open

Area: gripper transport

## Observation

One read of `0x0201` returned an empty response (0.1 s timeout) about
1.5 s after a close command on `BG04GZCT`. 150 consecutive reads per port
with the jaws stationary returned no failures.

## Impact

Without retry, one lost response during a gripper toggle raises `IOError`
and ends the control loop. `DHGripper._transact` resends up to
`max_retries` (2) times and logs each bad response.

## Evidence

Traceback: `bad response to func=0x03 reg=0x0201:` (empty). Stationary
read test: 0/150 failures on each port.
With `max_retries=2`: one open/close test run per gripper logged 2
`bad response` lines; both requests succeeded on retry.

## Hypotheses

- The controller answers late or not at all while or just after the motor
  moves.

## Next Experiment

Loop close/open with a register read after each move; count
`bad response (attempt …)` log lines and whether any request exhausts its
retries.

## Resolution

# ISSUE-008

Status: Open

Area: gripper initialization

## Observation

After `ur3_bimanual_reset.py`, the left gripper stood at 1000 instead of
500: `0x0103` (target) = 1000, `0x0202` (actual) = 1000. The right gripper
read 500 / 500.

## Impact

The jaw opens wider than in the training data, and the reported "open"
state does not match the configured position.

## Evidence

`initialize()` wrote `0x0100`=1, then polled `0x0200` immediately. On an
already-initialized unit `0x0200` reads 1 before the re-initialization
motion starts, so the poll returned at once; the open command (500) was
sent during the init motion, and init completion reset the target to 1000.
The outcome depends on timing (left lost, right won).

## Hypotheses

## Next Experiment

Fix in place: `init_settle_s` = 3.0 s wait after the init command (same as
the teleop pipeline), then poll `0x0200`; `UR3Arm` reads back `0x0103` after
opening and raises if it differs from `open_position`. To verify: run
`ur3_bimanual_reset.py` (or construct `DHGripper`, `initialize()`,
`open_jaw()`) and read `0x0103` / `0x0202` on both ports.

## Resolution

# ISSUE-009

Status: Open

Area: wrist depth slowdown

## Observation

`--depth-far-m` 0.30 / `--depth-near-m` 0.20 are estimates: fingertips sit
at roughly 13–16 cm from the D405 (finger depth 7–17 cm), so an object at
grasp height reads about that distance. No grasp has been measured.

## Impact

Too large: the arm crawls whenever it is near the table. Too small: the
slowdown starts after the approach is already fast and close.

## Evidence

Cameras-only measurements on 2026-10-19 (`docs/bimanual_inference.md` →
Wrist Depth Slowdown).

## Hypotheses

- Low surfaces (table, mats) inside the ROI slow the arm during transit at
  low height, not only before grasps.

## Next Experiment

Run `ur3_wrist_depth_probe.py`; jog each arm to (a) the height where slowing
should start and (b) just before closing on the target; set the two
thresholds from the readings. Then run the approach script and watch `d=` and
the speed in the status line.

## Resolution

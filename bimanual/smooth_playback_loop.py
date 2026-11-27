"""Dense, time-based chunk playback for fast and smooth motion.

Rows are consumed at DATASET_FPS * speed rows/s of wall-clock time while servoJ runs at
servo_hz; each tick commands the chunk sampled at a fractional cursor (linear interpolation
between rows), so speed-ups skip no planned rows. The joint limit caps the velocity of the
commanded trajectory (each target against the previous command), so servo tracking lag
does not throttle playback. Prefetch, alignment, and blending are in seconds:
- the next chunk is requested when prefetch_lead_s of playback remains;
- it starts at row (time since its observation) * row_rate (chunk_align);
- for blend_s after a switch the command is a cosine cross-fade from the old chunk, which
  keeps advancing, into the new one.
With an ApproachSlowdownConfig the speed multiple varies per tick (GraspApproachSpeed):
it drops towards slow_speed as a predicted gripper close approaches. Alignment then uses
the rows actually played since the observation.
With action_mode "velocity" each adopted chunk (joint velocities) is integrated into joint
positions starting from the last commanded joints (integrate_velocity_chunk), so playback,
limiting, and holding stay position-based (servoJ stops when commands stop).
"""

import dataclasses
import math
import time
from threading import Event
from typing import Optional

import numpy as np

from bimanual.arm_commander import ArmCommander
from bimanual.arm_pair import ArmPair
from bimanual.cameras import CameraRig
from bimanual.chunk_prefetcher import ChunkPrefetcher
from bimanual.chunk_track import ChunkTrack
from bimanual.approach_speed import GraspApproachSpeed
from bimanual.config import ApproachSlowdownConfig, RunConfig, SmoothPlaybackConfig
from bimanual.data_types import ArmState, BimanualState
from bimanual.grasp_wait import GraspWaiter
from bimanual.gripper_monitor import GripperOpeningMonitor
from bimanual.operator_commands import OperatorCommands
from bimanual.policy_client import GRIPPER_COLUMNS, split_action_row
from bimanual.session_driver import SessionEnd, drive_sessions
from bimanual.stats import InferenceStats, StatsSample, to_degrees
from bimanual.velocity_chunk import integrate_velocity_chunk

# A chunk switch counts as stalled if join() blocked longer than this.
STALL_THRESHOLD_MS = 5.0


class SmoothPlaybackLoop:
    def __init__(
        self,
        config: RunConfig,
        smooth: SmoothPlaybackConfig,
        cameras: CameraRig,
        stats: InferenceStats,
        commands: OperatorCommands,
        approach: Optional[ApproachSlowdownConfig] = None,
    ) -> None:
        smooth.validate(config.control.model_horizon)
        self._approach_speed: Optional[GraspApproachSpeed] = None
        if approach is not None:
            approach.validate(smooth.speed)
            if approach.use_depth and not config.cameras.wrist_depth.enabled:
                raise ValueError("depth slowdown needs CameraConfig.wrist_depth.enabled")
            self._approach_speed = GraspApproachSpeed(approach, smooth.speed, config.control.gripper_threshold,
                                                      GRIPPER_COLUMNS)
        self._config = config
        self._smooth = smooth
        self._cameras = cameras
        self._stats = stats
        self._commands = commands
        # servoJ time and the per-command joint limit follow the servo tick, not the row rate.
        self._commander = ArmCommander(dataclasses.replace(config.control, control_hz=smooth.servo_hz),
                                       limit_from_last_command=True)
        self._grasp_waiter = GraspWaiter(dataclasses.replace(config.control, control_hz=smooth.servo_hz))
        self._chunks = 0
        self._stalls = 0
        self._gripper_monitor: Optional[GripperOpeningMonitor] = None

    def run(self, stop_event: Event) -> None:
        # Server first: an unreachable server must fail before any arm or gripper is touched.
        prefetcher = ChunkPrefetcher(self._config.server, self._config.prompt, self._config.control.model_horizon)
        print(f"[Control] connected to policy server, metadata={prefetcher.server_metadata}")
        try:
            arms = ArmPair(self._config)
            print("[Control] both arms and grippers connected")
            if self._smooth.observe_gripper_opening:
                self._gripper_monitor = GripperOpeningMonitor(arms, self._smooth.gripper_poll_hz)
                self._gripper_monitor.start()
            try:
                drive_sessions(stop_event, arms, self._cameras, self._commands, self._commander,
                               lambda: self._run_session(stop_event, arms, prefetcher))
            finally:
                if self._gripper_monitor is not None:
                    self._gripper_monitor.stop()
                    self._gripper_monitor.join(timeout=2.0)
                arms.shutdown()
        finally:
            prefetcher.close()
            print(f"[Control] stopped ({self._stalls}/{self._chunks} chunk switches stalled)")

    def _observed_state(self, arms: ArmPair, stop_event: Event) -> BimanualState:
        """Arm state sent to the policy: measured gripper openings when observe_gripper_opening."""
        state = arms.read_state()
        if self._gripper_monitor is None:
            return state
        openings = self._gripper_monitor.latest()
        while None in openings and not stop_event.is_set():
            stop_event.wait(0.05)
            openings = self._gripper_monitor.latest()
        left, right = (0.0 if o is None else o for o in openings)
        return BimanualState(left=ArmState(state.left.joints, left), right=ArmState(state.right.joints, right))

    def _track(self, actions: np.ndarray, start_row: float, anchor: np.ndarray) -> ChunkTrack:
        if self._smooth.action_mode == "velocity":
            actions = integrate_velocity_chunk(actions, anchor, start_row, 1.0 / self._smooth.dataset_fps)
        return ChunkTrack(actions, start_row=start_row)

    def _left_off_rest(self, arms: ArmPair) -> Optional[float]:
        """Largest left-joint deviation from home_joints if beyond the tolerance, else None."""
        tolerance = self._smooth.left_rest_tolerance_rad
        if tolerance <= 0:
            return None
        deviation = float(np.abs(arms.left.read_state().joints - np.asarray(self._config.left.home_joints)).max())
        return deviation if deviation > tolerance else None

    def _end_row(self, track: ChunkTrack) -> float:
        return min(track.cursor + self._smooth.replan_rows - 1, float(track.last_row))

    def _run_session(self, stop_event: Event, arms: ArmPair, prefetcher: ChunkPrefetcher) -> SessionEnd:
        smooth = self._smooth
        tick_s = 1.0 / smooth.servo_hz
        # First command of a session is limited against the measured joints.
        self._commander.reset()
        deviation = self._left_off_rest(arms)
        if deviation is not None:
            print(f"[Control] left arm is {deviation:.4f} rad from its rest pose (tolerance "
                  f"{smooth.left_rest_tolerance_rad:g}); the policy saw it only there. "
                  "Press 'r' to move both arms home (left to the rest pose), then 'r' to start.", flush=True)
            return SessionEnd.NEEDS_HOME

        print("[Control] requesting first chunk of the session (blocking; the first request after a server start includes JIT) ...", flush=True)
        frames = self._cameras.latest()
        assert frames is not None
        observed = self._observed_state(arms, stop_event)
        first = prefetcher.infer_blocking(observed, frames)
        print(f"[Control] first chunk done ({first.latency_ms:.0f} ms)", flush=True)

        # Joints of the last command (velocity integration anchor); starts at the measured joints.
        last_command = np.zeros(14)
        last_command[0:6], last_command[7:13] = observed.left.joints, observed.right.joints
        current = self._track(first.actions, 0.0, last_command)
        end_row = self._end_row(current)
        previous: Optional[ChunkTrack] = None
        blend_start = 0.0
        obs_time: Optional[float] = None
        switch_infer_ms: Optional[float] = first.latency_ms
        switch_wait_ms = 0.0
        last_advance: Optional[float] = None
        commands = 0
        scaled = 0
        speed = smooth.speed
        rows_since_obs = 0.0
        if self._approach_speed is not None:
            state = arms.read_state()
            # Start from the slower source's target so a session that begins near a grasp starts slow.
            self._approach_speed.reset(smooth.speed)
            speed = self._approach_speed.update(current, (state.left.gripper > 0.5, state.right.gripper > 0.5),
                                                self._cameras.latest_wrist_depth(), time.perf_counter(), 1e9)

        try:
            while True:
                if stop_event.is_set():
                    return SessionEnd.STOP
                if self._commands.take_home_toggle():
                    return SessionEnd.HOME
                if not arms.all_running():
                    return SessionEnd.NOT_RUNNING
                if not self._cameras.is_alive():
                    raise RuntimeError("[Control] camera thread stopped")
                tick_start = time.perf_counter()

                row = current.sample()
                if previous is not None:
                    progress = (tick_start - blend_start) / smooth.blend_s
                    if progress >= 1.0:
                        previous = None
                    else:
                        weight = 0.5 - 0.5 * math.cos(math.pi * progress)
                        row = (1.0 - weight) * previous.sample() + weight * row
                left_action, right_action = split_action_row(row)

                state = arms.read_state()
                left_result = self._commander.apply(arms.left, state.left, left_action)
                right_result = self._commander.apply(arms.right, state.right, right_action)
                if left_result.ok:
                    last_command[0:6] = left_result.target
                if right_result.ok:
                    last_command[7:13] = right_result.target
                closing = self._commander.take_close_events()
                if closing and self._config.control.grasp_wait:
                    self._grasp_waiter.wait(arms, closing, stop_event)
                    return SessionEnd.REPLAN

                now = time.perf_counter()
                dt_s = 0.0 if last_advance is None else now - last_advance
                last_advance = now
                if self._approach_speed is not None:
                    closed = (state.left.gripper > 0.5, state.right.gripper > 0.5)
                    speed = self._approach_speed.update(current, closed, self._cameras.latest_wrist_depth(), now, dt_s)
                row_rate = smooth.dataset_fps * speed

                remaining_s = (end_row - current.cursor) / row_rate
                if obs_time is None and remaining_s <= smooth.prefetch_lead_s:
                    frames = self._cameras.latest()
                    assert frames is not None
                    prefetcher.start(self._observed_state(arms, stop_event), frames)
                    obs_time = time.perf_counter()
                    rows_since_obs = 0.0

                # Advance by wall-clock time, so a slow tick does not slow playback.
                rows = dt_s * row_rate
                current.advance(rows)
                if previous is not None:
                    previous.advance(rows)
                if obs_time is not None:
                    rows_since_obs += rows

                commands += 1
                scaled += int(left_result.scaled or right_result.scaled)
                status = f"L:{left_result.reason} R:{right_result.reason} scaled={100.0 * scaled / commands:.0f}%"
                depth = self._cameras.latest_wrist_depth()
                if depth is not None:
                    status += " d=" + "/".join(
                        f"{r.distance_m * 100:.0f}" if r.distance_m is not None else "?" for r in (depth.left, depth.right)
                    ) + "cm"
                if not (left_result.ok and right_result.ok):
                    print(f"[Safety] {status}")

                elapsed = time.perf_counter() - tick_start
                if elapsed < tick_s:
                    time.sleep(tick_s - elapsed)

                self._stats.record(
                    StatsSample(
                        loop_ms=(time.perf_counter() - tick_start) * 1000.0,
                        infer_ms=switch_infer_ms,
                        status=(f"{status} x{speed:.2f}@{smooth.servo_hz:g}Hz "
                                f"wait={switch_wait_ms:.0f}ms stalls={self._stalls}/{self._chunks}"),
                        left_step_deg=to_degrees(left_result.raw_step),
                        right_step_deg=to_degrees(right_result.raw_step),
                        left_gripper=left_action.gripper,
                        right_gripper=right_action.gripper,
                    )
                )
                switch_infer_ms = None

                if current.cursor > end_row:
                    if obs_time is None:  # chunk shorter than the lead: request now
                        frames = self._cameras.latest()
                        assert frames is not None
                        prefetcher.start(self._observed_state(arms, stop_event), frames)
                        obs_time = time.perf_counter()
                    result = prefetcher.join()
                    self._chunks += 1
                    if result.wait_ms > STALL_THRESHOLD_MS:
                        self._stalls += 1
                    switch_time = time.perf_counter()
                    # Rows played since the observation (equals elapsed time x row rate at constant speed).
                    skip_rows = rows_since_obs if smooth.chunk_align else 0.0
                    previous = current if smooth.blend_s > 0 else None
                    blend_start = switch_time
                    current = self._track(result.actions, skip_rows, last_command)
                    end_row = self._end_row(current)
                    obs_time = None
                    switch_infer_ms = result.latency_ms
                    switch_wait_ms = result.wait_ms
        finally:
            prefetcher.discard()

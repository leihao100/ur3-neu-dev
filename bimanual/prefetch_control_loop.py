"""Receding-horizon loop with one-chunk async prefetch, time alignment, and boundary blending.

Per chunk: execute rows at control_hz; when prefetch_lead rows remain, snapshot a fresh
observation and request the next chunk on a background thread; at the chunk end, join
and swap. The adopted chunk skips the rows that elapsed since its observation
(chunk_align) and cross-fades its first blend_steps rows from the last commanded row.
Design follows g1-client openpi/main.py (_run_inference_loop).

With stride > 1 each received chunk is subsampled to rows 0, stride, 2*stride, ...
before execution, so the same rows play back stride times faster.
"""

import time
from threading import Event
from typing import Optional

import numpy as np

from bimanual.arm_commander import ArmCommander
from bimanual.arm_pair import ArmPair
from bimanual.cameras import CameraRig
from bimanual.chunk_prefetcher import ChunkPrefetcher
from bimanual.config import PrefetchConfig, RunConfig
from bimanual.grasp_wait import GraspWaiter
from bimanual.operator_commands import OperatorCommands
from bimanual.policy_client import split_action_row
from bimanual.session_driver import SessionEnd, drive_sessions
from bimanual.stats import InferenceStats, StatsSample, to_degrees

# A chunk boundary counts as stalled if join() blocked longer than this.
STALL_THRESHOLD_MS = 5.0


class PrefetchControlLoop:
    def __init__(
        self,
        config: RunConfig,
        prefetch: PrefetchConfig,
        cameras: CameraRig,
        stats: InferenceStats,
        commands: OperatorCommands,
    ) -> None:
        prefetch.validate(config.control)
        self._config = config
        self._prefetch = prefetch
        self._cameras = cameras
        self._stats = stats
        self._commands = commands
        self._commander = ArmCommander(config.control)
        self._grasp_waiter = GraspWaiter(config.control)
        self._chunks = 0
        self._stalls = 0

    def run(self, stop_event: Event) -> None:
        # Server first: an unreachable server must fail before any arm or gripper is touched.
        prefetcher = ChunkPrefetcher(self._config.server, self._config.prompt, self._config.control.model_horizon)
        print(f"[Control] connected to policy server, metadata={prefetcher.server_metadata}")
        try:
            arms = ArmPair(self._config)
            print("[Control] both arms and grippers connected")
            try:
                drive_sessions(stop_event, arms, self._cameras, self._commands, self._commander,
                               lambda: self._run_session(stop_event, arms, prefetcher))
            finally:
                arms.shutdown()
        finally:
            prefetcher.close()
            print(f"[Control] stopped ({self._stalls}/{self._chunks} chunk boundaries stalled)")

    def _run_session(self, stop_event: Event, arms: ArmPair, prefetcher: ChunkPrefetcher) -> SessionEnd:
        control = self._config.control
        prefetch = self._prefetch

        print("[Control] requesting first chunk of the session (blocking; the first request after a server start includes JIT) ...", flush=True)
        frames = self._cameras.latest()
        assert frames is not None
        first = prefetcher.infer_blocking(arms.read_state(), frames)
        print(f"[Control] first chunk done ({first.latency_ms:.0f} ms)", flush=True)

        chunk = first.actions[::prefetch.stride]
        horizon = chunk.shape[0]
        start_idx = 0
        last_row: Optional[np.ndarray] = None
        # Blend only into a swapped-in chunk, never inside the session's first chunk.
        blend_active = False
        boundary_infer_ms: Optional[float] = first.latency_ms
        boundary_wait_ms = 0.0

        try:
            while True:
                end_idx = min(start_idx + control.replan_steps, horizon)
                n = end_idx - start_idx
                lead = min(prefetch.prefetch_lead, n)
                pending_skip = 0

                for i in range(n):
                    if stop_event.is_set():
                        return SessionEnd.STOP
                    if self._commands.take_home_toggle():
                        return SessionEnd.HOME
                    if not arms.all_running():
                        return SessionEnd.NOT_RUNNING
                    if not self._cameras.is_alive():
                        raise RuntimeError("[Control] camera thread stopped")
                    step_start = time.perf_counter()

                    row = chunk[start_idx + i]
                    if blend_active and last_row is not None and i < prefetch.blend_steps:
                        alpha = (i + 1) / (prefetch.blend_steps + 1)
                        row = (1.0 - alpha) * last_row + alpha * row
                    left_action, right_action = split_action_row(row)

                    state = arms.read_state()
                    left_result = self._commander.apply(arms.left, state.left, left_action)
                    right_result = self._commander.apply(arms.right, state.right, right_action)
                    closing = self._commander.take_close_events()
                    if closing and self._config.control.grasp_wait:
                        self._grasp_waiter.wait(arms, closing, stop_event)
                        return SessionEnd.REPLAN
                    last_row = row

                    if not prefetcher.in_flight and (n - i) <= lead:
                        frames = self._cameras.latest()
                        assert frames is not None
                        prefetcher.start(arms.read_state(), frames)
                        # Rows still to run after this snapshot = how stale the next chunk is on adoption.
                        pending_skip = (n - 1 - i) if prefetch.chunk_align else 0

                    status = f"L:{left_result.reason} R:{right_result.reason}"
                    if not (left_result.ok and right_result.ok):
                        print(f"[Safety] {status}")

                    elapsed = time.perf_counter() - step_start
                    if elapsed < control.step_time_s:
                        time.sleep(control.step_time_s - elapsed)

                    self._stats.record(
                        StatsSample(
                            loop_ms=(time.perf_counter() - step_start) * 1000.0 + (boundary_wait_ms if i == 0 else 0.0),
                            infer_ms=boundary_infer_ms if i == 0 else None,
                            status=f"{status} wait={boundary_wait_ms:.0f}ms stalls={self._stalls}/{self._chunks}",
                            left_step_deg=to_degrees(left_result.raw_step),
                            right_step_deg=to_degrees(right_result.raw_step),
                            left_gripper=left_action.gripper,
                            right_gripper=right_action.gripper,
                        )
                    )

                result = prefetcher.join()
                self._chunks += 1
                if result.wait_ms > STALL_THRESHOLD_MS:
                    self._stalls += 1
                chunk = result.actions[::prefetch.stride]
                start_idx = min(pending_skip, horizon - 1)
                blend_active = True
                boundary_infer_ms = result.latency_ms
                boundary_wait_ms = result.wait_ms
        finally:
            prefetcher.discard()

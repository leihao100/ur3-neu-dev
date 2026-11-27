"""15 Hz observe -> infer -> limit -> command loop for both arms (blocking chunk boundaries)."""

import time
from threading import Event

from bimanual.arm_commander import ArmCommander
from bimanual.arm_pair import ArmPair
from bimanual.cameras import CameraRig
from bimanual.config import RunConfig
from bimanual.grasp_wait import GraspWaiter
from bimanual.operator_commands import OperatorCommands
from bimanual.policy_client import BimanualPolicy
from bimanual.stats import InferenceStats, StatsSample, to_degrees


class BimanualControlLoop:
    def __init__(
        self, config: RunConfig, cameras: CameraRig, stats: InferenceStats, commands: OperatorCommands
    ) -> None:
        self._config = config
        self._cameras = cameras
        self._stats = stats
        self._commands = commands
        self._commander = ArmCommander(config.control)
        self._grasp_waiter = GraspWaiter(config.control)

    def run(self, stop_event: Event) -> None:
        # Server first: an unreachable server must fail before any arm or gripper is touched.
        policy = BimanualPolicy(self._config.server, self._config.control.replan_steps, self._config.prompt)
        print(f"[Control] connected to policy server, metadata={policy.server_metadata}")
        try:
            arms = ArmPair(self._config)
            print("[Control] both arms and grippers connected")
            try:
                self._loop(stop_event, arms, policy)
            finally:
                arms.shutdown()
        finally:
            policy.close()
            print("[Control] stopped")

    def _loop(self, stop_event: Event, arms: ArmPair, policy: BimanualPolicy) -> None:
        control = self._config.control
        first_inference = True
        parked = False

        while not stop_event.is_set():
            loop_start = time.perf_counter()

            if not arms.all_running():
                print(f"[Control] waiting for both arms in RUNNING mode "
                      f"(left={arms.left.is_running()}, right={arms.right.is_running()})")
                policy.reset()
                stop_event.wait(timeout=1.0)
                continue

            if not self._cameras.is_alive():
                raise RuntimeError("[Control] camera thread stopped")
            if self._commands.take_home_toggle():
                policy.reset()
                if parked:
                    parked = False
                    print("[Control] resuming inference", flush=True)
                else:
                    self._commander.go_home(arms)
                    parked = True
                continue
            if parked:
                stop_event.wait(timeout=0.05)
                continue

            frames = self._cameras.latest()
            if frames is None:
                print("[Control] waiting for camera frames ...")
                stop_event.wait(timeout=0.1)
                continue

            state = arms.read_state()

            if first_inference:
                print("[Control] first inference (server-side JIT may take minutes) ...", flush=True)
            action = policy.infer(state, frames)
            if first_inference:
                print(f"[Control] first inference done ({action.latency_ms:.0f} ms)")
                first_inference = False

            left_result = self._commander.apply(arms.left, state.left, action.left)
            right_result = self._commander.apply(arms.right, state.right, action.right)
            closing = self._commander.take_close_events()
            if closing and control.grasp_wait:
                self._grasp_waiter.wait(arms, closing, stop_event)
                policy.reset()  # the cached chunk predates the grasp

            status = f"L:{left_result.reason} R:{right_result.reason}"
            if not (left_result.ok and right_result.ok):
                print(f"[Safety] {status}")

            elapsed = time.perf_counter() - loop_start
            if elapsed < control.step_time_s:
                time.sleep(control.step_time_s - elapsed)

            self._stats.record(
                StatsSample(
                    loop_ms=(time.perf_counter() - loop_start) * 1000.0,
                    infer_ms=action.latency_ms if action.inferred else None,
                    status=status,
                    left_step_deg=to_degrees(left_result.raw_step),
                    right_step_deg=to_degrees(right_result.raw_step),
                    left_gripper=action.left.gripper,
                    right_gripper=action.right.gripper,
                )
            )

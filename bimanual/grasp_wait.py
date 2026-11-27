"""Hold both arms while a gripper closes, until the grip state settles or a timeout."""

import time
from threading import Event
from typing import Sequence

from bimanual.arm_pair import ArmPair
from bimanual.config import ControlConfig

GRIP_STATE_NAMES = {1: "reached position (nothing grasped)", 2: "object caught", 3: "object dropped"}


class GraspWaiter:
    def __init__(self, control: ControlConfig) -> None:
        # control.control_hz / step_time_s set the hold command rate and servoJ time.
        self._control = control

    def wait(self, arms: ArmPair, closing: Sequence[str], stop_event: Event) -> None:
        control = self._control
        hold = {arm.name: arm.read_state().joints for arm in arms.both()}
        pending = set(closing)
        start = time.perf_counter()
        print(f"[Grasp] holding arms while {', '.join(sorted(pending))} gripper closes ...", flush=True)
        while pending and not stop_event.is_set():
            tick_start = time.perf_counter()
            for arm in arms.both():
                arm.servo_to(hold[arm.name], control)
            elapsed = tick_start - start
            if elapsed >= control.grasp_min_wait_s:
                for arm in arms.both():
                    if arm.name in pending:
                        state = arm.read_grip_state()
                        if state is not None and state != 0:
                            print(f"[Grasp] {arm.name}: {GRIP_STATE_NAMES.get(state, state)} after {elapsed:.2f} s")
                            pending.discard(arm.name)
            if pending and elapsed >= control.grasp_timeout_s:
                print(f"[Grasp] timeout {control.grasp_timeout_s:.1f} s, still moving: {', '.join(sorted(pending))}")
                break
            remaining = control.step_time_s - (time.perf_counter() - tick_start)
            if remaining > 0:
                time.sleep(remaining)

"""Turns one action row into limited arm/gripper commands; homes both arms."""

from typing import Dict, List, Tuple

import numpy as np

from bimanual.arm import UR3Arm
from bimanual.arm_pair import ArmPair
from bimanual.config import ControlConfig
from bimanual.data_types import ArmAction, ArmState
from bimanual.safety import JointStepLimiter, LimitResult


class ArmCommander:
    """limit_from_last_command=False: each target is limited against the measured joints.
    limit_from_last_command=True: against the previous commanded target (a cap on command
    velocity that ignores servo tracking lag); the first command after reset() is limited
    against the measured joints."""

    def __init__(self, control: ControlConfig, limit_from_last_command: bool = False) -> None:
        self._control = control
        self._limiter = JointStepLimiter(control.max_joint_step_rad)
        self._limit_from_last_command = limit_from_last_command
        self._last_command: Dict[str, np.ndarray] = {}
        self._close_events: List[str] = []

    def reset(self) -> None:
        self._last_command.clear()

    def apply(self, arm: UR3Arm, state: ArmState, action: ArmAction) -> LimitResult:
        reference = state.joints
        if self._limit_from_last_command and arm.name in self._last_command:
            reference = self._last_command[arm.name]
        result = self._limiter.limit(reference, action.joints)
        if result.ok:
            arm.servo_to(result.target, self._control)
            self._last_command[arm.name] = result.target
        close = action.gripper > self._control.gripper_threshold
        if arm.set_gripper(close):
            print(f"[Gripper] {arm.name} {'close' if close else 'open'} (action={action.gripper:.3f})")
            if close:
                self._close_events.append(arm.name)
        return result

    def take_close_events(self) -> Tuple[str, ...]:
        """Names of arms whose gripper was commanded closed since the last call."""
        events = tuple(self._close_events)
        self._close_events.clear()
        return events

    def go_home(self, arms: ArmPair) -> None:
        print("[Control] 'r': opening grippers, moving both arms to home ...", flush=True)
        for arm in arms.both():
            arm.set_gripper(False)
        # One arm at a time, as in the teleop startup home.
        for arm in arms.both():
            arm.move_home(self._control)
            print(f"[Control] {arm.name} at home")
        print("[Control] PARKED at home. Reset the scene, then press 'r' to resume inference.", flush=True)

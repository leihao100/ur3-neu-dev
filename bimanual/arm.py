"""One UR3 arm with its DH AG-105 gripper."""

from typing import Optional

import numpy as np
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface

from bimanual.config import ArmConfig, ControlConfig
from bimanual.data_types import ArmState
from bimanual.gripper import DHGripper

ROBOT_MODE_RUNNING = 7


class UR3Arm:
    """Owns the RTDE connections and the commanded gripper state of one arm."""

    def __init__(self, config: ArmConfig) -> None:
        self.name = config.name
        self._home_joints = config.home_joints
        self._receive = RTDEReceiveInterface(config.robot_host)
        mode = self._receive.getRobotMode()
        if mode != ROBOT_MODE_RUNNING:
            self._receive.disconnect()
            raise RuntimeError(
                f"[Arm {self.name}] {config.robot_host} robot mode {mode}, need {ROBOT_MODE_RUNNING} (RUNNING): "
                "power on, release brakes, enable Remote Control on the pendant"
            )
        try:
            self._control = RTDEControlInterface(config.robot_host)
        except RuntimeError as exc:
            self._receive.disconnect()
            if "already in use" in str(exc):
                raise RuntimeError(
                    f"[Arm {self.name}] {config.robot_host}: RTDE input registers are taken, most likely by another "
                    "RTDE control client (e.g. the teleop pipeline: ps -u jingwu -o pid,args | grep -E "
                    "'teleop|ros2'; ss -tn | grep ':30004'). Stop it first."
                ) from exc
            raise
        self._gripper = DHGripper(config.gripper)
        # Initialization homes the jaw; then open it so the reported state starts true.
        self._gripper.initialize()
        self._gripper.open_jaw()
        target = self._gripper.read_target_position()
        if target != config.gripper.open_position:
            raise RuntimeError(
                f"[Arm {self.name}] gripper target position {target} after open, "
                f"expected {config.gripper.open_position}"
            )
        self._gripper_closed = False

    def is_running(self) -> bool:
        return self._receive.getRobotMode() == ROBOT_MODE_RUNNING

    def read_state(self) -> ArmState:
        joints = np.asarray(self._receive.getActualQ(), dtype=np.float64)
        return ArmState(joints=joints, gripper=1.0 if self._gripper_closed else 0.0)

    def servo_to(self, joints: np.ndarray, control: ControlConfig) -> None:
        self._control.servoJ(
            joints.tolist(),
            control.servo_velocity,
            control.servo_acceleration,
            control.step_time_s,
            control.servo_lookahead_s,
            control.servo_gain,
        )

    def read_gripper_opening(self) -> Optional[float]:
        """Measured jaw opening as a fraction of the stroke (0x0202 / 1000; 0.5 = open command);
        None if the read failed."""
        try:
            return self._gripper.read_position() / 1000.0
        except IOError as exc:
            print(f"[Gripper] {self.name} opening read failed: {exc}")
            return None

    def move_home(self, control: ControlConfig) -> None:
        """Stop servoing, then blocking moveJ to the configured home pose."""
        self._control.servoStop()
        if not self._control.moveJ(list(self._home_joints), control.home_speed, control.home_acceleration):
            raise RuntimeError(
                f"[Arm {self.name}] moveJ to home failed: robot mode {self._receive.getRobotMode()}, "
                f"safety mode {self._receive.getSafetyMode()} (1 normal, 3 protective stop), "
                f"runtime state {self._receive.getRuntimeState()}, "
                f"control script running {self._control.isProgramRunning()}, "
                f"max |joint - home| {float(np.abs(self.read_state().joints - np.asarray(self._home_joints)).max()):.4f} rad"
            )

    def set_gripper(self, closed: bool) -> bool:
        """Command the gripper on a state change. Returns True if a command was sent."""
        if closed == self._gripper_closed:
            return False
        if closed:
            self._gripper.close_jaw()
        else:
            self._gripper.open_jaw()
        self._gripper_closed = closed
        return True

    def read_grip_state(self) -> Optional[int]:
        """0 moving, 1 reached, 2 object caught, 3 object dropped; None if the read failed."""
        try:
            return self._gripper.read_grip_state()
        except IOError as exc:
            print(f"[Gripper] {self.name} grip state read failed: {exc}")
            return None

    def shutdown(self) -> None:
        try:
            self._control.servoStop()
            self._control.stopScript()
        finally:
            self._gripper.shutdown()
            self._receive.disconnect()

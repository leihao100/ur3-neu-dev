"""Both UR3 arms: ordered connection, combined state read, and shutdown."""

from typing import Tuple

from bimanual.arm import UR3Arm
from bimanual.config import RunConfig
from bimanual.data_types import BimanualState


class ArmPair:
    def __init__(self, config: RunConfig) -> None:
        self.left = UR3Arm(config.left)
        try:
            self.right = UR3Arm(config.right)
        except BaseException:
            self.left.shutdown()
            raise

    def both(self) -> Tuple[UR3Arm, UR3Arm]:
        return self.left, self.right

    def all_running(self) -> bool:
        return self.left.is_running() and self.right.is_running()

    def read_state(self) -> BimanualState:
        return BimanualState(left=self.left.read_state(), right=self.right.read_state())

    def shutdown(self) -> None:
        for arm in self.both():
            try:
                arm.shutdown()
            except Exception as exc:
                print(f"[Arms] {arm.name} shutdown: {exc}")

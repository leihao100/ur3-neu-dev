"""Session handling shared by the chunk loops: wait for RUNNING and frames, run a
session, and home + park on 'r' until 'r' resumes."""

import enum
from threading import Event
from typing import Callable

from bimanual.arm_commander import ArmCommander
from bimanual.arm_pair import ArmPair
from bimanual.cameras import CameraRig
from bimanual.operator_commands import OperatorCommands


class SessionEnd(enum.Enum):
    STOP = "stop"
    HOME = "home"
    NOT_RUNNING = "not_running"
    REPLAN = "replan"  # e.g. after a grasp wait: start over from a fresh chunk
    NEEDS_HOME = "needs_home"  # arms not in the start pose: wait for 'r', home, then park


def drive_sessions(
    stop_event: Event,
    arms: ArmPair,
    cameras: CameraRig,
    commands: OperatorCommands,
    commander: ArmCommander,
    run_session: Callable[[], SessionEnd],
) -> None:
    parked = False
    needs_home = False
    while not stop_event.is_set():
        if needs_home:
            if commands.take_home_toggle():
                needs_home = False
                commander.go_home(arms)
                parked = True
            else:
                stop_event.wait(timeout=0.05)
            continue
        if parked:
            if commands.take_home_toggle():
                parked = False
                print("[Control] resuming inference", flush=True)
            else:
                stop_event.wait(timeout=0.05)
            continue
        if not arms.all_running():
            print(f"[Control] waiting for both arms in RUNNING mode "
                  f"(left={arms.left.is_running()}, right={arms.right.is_running()})")
            stop_event.wait(timeout=1.0)
            continue
        if not cameras.is_alive():
            raise RuntimeError("[Control] camera thread stopped")
        if cameras.latest() is None:
            stop_event.wait(timeout=0.1)
            continue

        end = run_session()
        if end is SessionEnd.HOME:
            commander.go_home(arms)
            parked = True
        elif end is SessionEnd.NEEDS_HOME:
            needs_home = True
        elif end is SessionEnd.NOT_RUNNING:
            print("[Control] an arm left RUNNING mode; session ended")

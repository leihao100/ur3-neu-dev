"""Process wiring shared by the inference entry points: view, cameras, control thread, shutdown."""

from threading import Event, Thread
from typing import Callable, Protocol

from bimanual.cameras import CameraRig
from bimanual.config import RunConfig
from bimanual.display import CameraDisplay
from bimanual.operator_commands import OperatorCommands
from bimanual.stats import InferenceStats
from bimanual.status_view import StatusView
from bimanual.terminal_view import TerminalStatsView

CAMERA_READY_TIMEOUT_S = 10.0


class ControlLoop(Protocol):
    def run(self, stop_event: Event) -> None: ...


ControlLoopFactory = Callable[[CameraRig, InferenceStats, OperatorCommands], ControlLoop]


def run(config: RunConfig, headless: bool, make_control_loop: ControlLoopFactory) -> None:
    stop_event = Event()
    stats = InferenceStats(config.stats_window)
    commands = OperatorCommands()
    cameras = CameraRig(config.cameras)

    # The view is built before any thread starts: a missing display must fail
    # before the robots are connected.
    view: StatusView = TerminalStatsView(stats, commands) if headless else CameraDisplay(cameras, stats, commands)

    cameras.start()
    if not cameras.wait_ready(timeout_s=CAMERA_READY_TIMEOUT_S):
        cameras.stop()
        raise SystemExit("[Main] cameras not ready (see [Camera] error above); robots not touched")
    control_loop = make_control_loop(cameras, stats, commands)

    def run_control() -> None:
        try:
            control_loop.run(stop_event)
        finally:
            stop_event.set()

    control = Thread(target=run_control, name="ControlLoop")
    control.start()

    view.run(stop_event)
    stop_event.set()
    print("\nShutting down (waiting for the control loop to stop both arms) ...")
    control.join()
    cameras.stop()
    cameras.join(timeout=2)
    print("Done.")

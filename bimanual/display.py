"""tkinter window: three camera tiles + loop statistics (must run on the main thread)."""

import signal
import tkinter as tk
from threading import Event

from PIL import Image, ImageTk

from bimanual.cameras import CameraRig
from bimanual.operator_commands import OperatorCommands
from bimanual.stats import InferenceStats
from bimanual.stats_format import format_snapshot

REFRESH_MS = 33
STOP_POLL_MS = 200


class CameraDisplay:
    """Creates the Tk root on construction, so a missing display fails before any hardware starts."""

    def __init__(self, cameras: CameraRig, stats: InferenceStats, commands: OperatorCommands) -> None:
        self._cameras = cameras
        self._stats = stats
        self._commands = commands
        self._root = tk.Tk()
        self._root.title("UR3 Bimanual Pi0.5 Inference  —  r: home + park / resume")
        self._image_label = tk.Label(self._root)
        self._image_label.pack()
        self._stats_label = tk.Label(
            self._root, text="Waiting for inference ...", font=("Courier", 11),
            justify=tk.LEFT, anchor="w", bg="black", fg="lime",
        )
        self._stats_label.pack(fill=tk.X)

    def run(self, stop_event: Event) -> None:
        root = self._root

        def close() -> None:
            stop_event.set()
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", close)
        signal.signal(signal.SIGINT, lambda *_: close())
        signal.signal(signal.SIGTERM, lambda *_: close())
        root.bind("<KeyPress-r>", lambda _event: self._commands.request_home_toggle())

        def refresh() -> None:
            frame = self._cameras.latest_display()
            if frame is not None:
                photo = ImageTk.PhotoImage(Image.fromarray(frame))
                self._image_label.photo = photo
                self._image_label.configure(image=photo)
            snap = self._stats.snapshot()
            if snap is not None:
                self._stats_label.configure(text=format_snapshot(snap))
            root.after(REFRESH_MS, refresh)

        def poll_stop() -> None:
            if stop_event.is_set():
                root.destroy()
                return
            root.after(STOP_POLL_MS, poll_stop)

        refresh()
        poll_stop()
        root.mainloop()

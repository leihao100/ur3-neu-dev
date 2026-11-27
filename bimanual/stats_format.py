"""Text rendering of a StatsSnapshot, shared by the window and terminal views."""

from typing import Tuple

from bimanual.stats import StatsSnapshot


def _format_step(step_deg: Tuple[float, ...]) -> str:
    return "[" + ", ".join(f"{v:+6.2f}" for v in step_deg) + "]"


def format_snapshot(snap: StatsSnapshot) -> str:
    last = snap.last
    return "\n".join(
        [
            f"Steps: {snap.step_count}   Loop: {snap.loop_hz:.1f} Hz ({snap.loop_ms:.1f} ms)   "
            f"Infer: {snap.infer_ms:.0f} ms (max {snap.infer_max_ms:.0f})   Status: {last.status}",
            f"L dq(deg): {_format_step(last.left_step_deg)}  grip={last.left_gripper:.2f}",
            f"R dq(deg): {_format_step(last.right_step_deg)}  grip={last.right_gripper:.2f}",
        ]
    )

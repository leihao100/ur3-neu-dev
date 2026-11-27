"""Command-line options for the smooth playback entry points."""

import argparse
import dataclasses
from dataclasses import dataclass

from bimanual.cli_args import add_prompt_arg
from bimanual.config import DATASET_FPS, DEFAULT_RUN_CONFIG, RunConfig, SmoothPlaybackConfig

# Default joint speed cap ceiling (rad/s); UR3 base/shoulder/elbow are limited to 3.14 rad/s.
DEFAULT_SPEED_CAP_CEILING = 2.0


@dataclass(frozen=True)
class SmoothRun:
    config: RunConfig
    smooth: SmoothPlaybackConfig


def add_smooth_args(parser: argparse.ArgumentParser) -> None:
    d = SmoothPlaybackConfig()
    base = DEFAULT_RUN_CONFIG.control
    parser.add_argument("--headless", action="store_true", help="no window; print loop statistics to the terminal")
    parser.add_argument("--model-horizon", type=int, default=base.model_horizon,
                        help="action_horizon of the served config (pi05_ur3_test_lora: 10, *_h32: 32)")
    parser.add_argument("--speed", type=float, default=d.speed, help="playback speed multiple of the demonstration")
    parser.add_argument("--servo-hz", type=float, default=d.servo_hz,
                        help="servoJ command rate; 15*speed plays every row once")
    parser.add_argument("--replan-rows", type=int, default=None,
                        help="rows of each chunk played before switching (default: model-horizon)")
    parser.add_argument("--prefetch-lead-s", type=float, default=d.prefetch_lead_s,
                        help="request the next chunk when this much playback time remains")
    parser.add_argument("--blend-s", type=float, default=d.blend_s, help="cross-fade duration after a switch (0 = off)")
    parser.add_argument("--no-chunk-align", action="store_false", dest="chunk_align",
                        help="start every new chunk at row 0 instead of skipping elapsed rows")
    parser.add_argument("--max-joint-speed", type=float, default=None,
                        help=f"per-joint speed cap in rad/s (default: min(base cap x speed, {DEFAULT_SPEED_CAP_CEILING}))")
    parser.add_argument("--servo-lookahead", type=float, default=base.servo_lookahead_s,
                        help="servoJ lookahead time in s (0.03-0.2; larger = smoother, more lag)")
    add_prompt_arg(parser)
    parser.add_argument("--no-grasp-wait", action="store_false", dest="grasp_wait",
                        help="do not hold the arms while a gripper closes")
    parser.add_argument("--grasp-timeout-s", type=float, default=base.grasp_timeout_s,
                        help="longest hold while a gripper closes")


def smooth_run_from_args(
    args: argparse.Namespace,
    dataset_fps: float = DATASET_FPS,
    action_mode: str = "position",
    observe_gripper_opening: bool = False,
    left_rest_tolerance_rad: float = 0.0,
) -> SmoothRun:
    base = DEFAULT_RUN_CONFIG.control
    smooth = SmoothPlaybackConfig(
        speed=args.speed, servo_hz=args.servo_hz,
        replan_rows=args.replan_rows if args.replan_rows is not None else args.model_horizon,
        prefetch_lead_s=args.prefetch_lead_s, blend_s=args.blend_s, chunk_align=args.chunk_align,
        dataset_fps=dataset_fps, action_mode=action_mode, observe_gripper_opening=observe_gripper_opening,
        left_rest_tolerance_rad=left_rest_tolerance_rad,
    )
    smooth.validate(args.model_horizon)
    speed_cap = (args.max_joint_speed if args.max_joint_speed is not None
                 else min(base.max_joint_speed_rad_s * args.speed, DEFAULT_SPEED_CAP_CEILING))
    control = dataclasses.replace(base, model_horizon=args.model_horizon, replan_steps=args.model_horizon,
                                  max_joint_speed_rad_s=speed_cap, servo_lookahead_s=args.servo_lookahead,
                                  grasp_wait=args.grasp_wait, grasp_timeout_s=args.grasp_timeout_s)
    config = dataclasses.replace(DEFAULT_RUN_CONFIG, control=control, prompt=args.prompt)
    print(f"[Main] model horizon {args.model_horizon}, {smooth.action_mode} actions at {smooth.dataset_fps:g} fps, "
          f"speed x{smooth.speed:g} ({smooth.row_rate:g} rows/s), "
          f"servoJ {smooth.servo_hz:g} Hz ({smooth.row_rate / smooth.servo_hz:.2f} rows/command), "
          f"{smooth.replan_rows} rows per chunk")
    print(f"[Main] prefetch lead {smooth.prefetch_lead_s:g} s, blend {smooth.blend_s:g} s, "
          f"chunk align {'on' if smooth.chunk_align else 'off'}, joint speed cap {speed_cap:.2f} rad/s "
          f"({speed_cap / smooth.servo_hz:.4f} rad/command), servo lookahead {args.servo_lookahead:g} s, "
          f"grasp wait {'on (timeout %.1f s)' % args.grasp_timeout_s if args.grasp_wait else 'off'}")
    print(f"[Main] prompt: {args.prompt!r}")
    return SmoothRun(config=config, smooth=smooth)

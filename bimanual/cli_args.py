"""Command-line options shared by the inference entry points."""

import argparse
import dataclasses

from bimanual.config import DEFAULT_RUN_CONFIG, RunConfig


def add_prompt_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", default=DEFAULT_RUN_CONFIG.prompt,
                        help="task prompt; must match the training task string of the served checkpoint")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--headless", action="store_true", help="no window; print loop statistics to the terminal")
    parser.add_argument("--control-hz", type=float, default=DEFAULT_RUN_CONFIG.control.control_hz,
                        help="control loop rate; one action row per step (dataset: 15 Hz)")
    parser.add_argument("--model-horizon", type=int, default=DEFAULT_RUN_CONFIG.control.model_horizon,
                        help="action_horizon of the served config (pi05_ur3_test_lora: 10, "
                             "pi05_ur3_test_lora_h32: 32)")
    parser.add_argument("--replan-steps", type=int, default=None,
                        help="action rows executed per server request, 1..model-horizon (default: model-horizon)")
    add_prompt_arg(parser)
    parser.add_argument("--no-grasp-wait", action="store_false", dest="grasp_wait",
                        help="do not hold the arms while a gripper closes")
    parser.add_argument("--grasp-timeout-s", type=float, default=DEFAULT_RUN_CONFIG.control.grasp_timeout_s,
                        help="longest hold while a gripper closes")


def run_config_from_args(args: argparse.Namespace) -> RunConfig:
    replan_steps = args.replan_steps if args.replan_steps is not None else args.model_horizon
    control = dataclasses.replace(DEFAULT_RUN_CONFIG.control, control_hz=args.control_hz,
                                  model_horizon=args.model_horizon, replan_steps=replan_steps,
                                  grasp_wait=args.grasp_wait, grasp_timeout_s=args.grasp_timeout_s)
    print(f"[Main] model horizon {control.model_horizon}, control {control.control_hz:g} Hz, "
          f"{control.replan_steps} steps per inference "
          f"(~{control.control_hz / control.replan_steps:.2f} inferences/s), "
          f"joint step limit {control.max_joint_step_rad:.4f} rad, "
          f"grasp wait {'on (timeout %.1f s)' % control.grasp_timeout_s if control.grasp_wait else 'off'}")
    print(f"[Main] prompt: {args.prompt!r}")
    return dataclasses.replace(DEFAULT_RUN_CONFIG, control=control, prompt=args.prompt)

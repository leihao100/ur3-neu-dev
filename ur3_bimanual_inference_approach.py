"""
ur3_bimanual_inference_approach.py — 双臂 UR3 Pi0.5 推理：快速播放，接近夹取时自动减速

在 ur3_bimanual_inference_smooth.py（稠密加速播放 + 换块平滑 + 预取）的基础上，播放速度随
“距离预测的夹取还有多少行”变化：
- 每个伺服周期在当前动作块里向前找夹爪由开变闭的第一行（只看当前张开的夹爪）；
- 距离 ≥ --slow-start-rows 行：--speed（快）；≤ --slow-full-rows 行：--slow-speed（慢，默认示教速度 1×）；
  中间线性过渡。速度变化率不超过 --speed-slew（倍速/秒），换块时不会突变；
- 腕部 D405 深度：测手指尖下方中间区域到最近表面的距离（只看张开的夹爪），≥ --depth-far-m 全速，
  ≤ --depth-near-m 慢速；读数缺失/过期/有效像素太少按“近”处理（减速）。与上一条取较慢者。
  阈值用 ur3_wrist_depth_probe.py 实测校准；--no-depth-slowdown / --no-model-slowdown 单独关闭。
- 夹爪闭合后：夹取等待（两臂保持、读夹爪状态）→ 新动作块里没有待夹取 → 恢复快速。
- 每个动作块只预测其观测之后 32 行；默认 --replan-rows 16（每播放 16 行就换块），否则 4× 时
  夹取在块里出现得太晚，来不及减速（仿真：32 行时闭合瞬间仍为 2.3×，16 行时为 1.0×）。
1 行 = 示教中的 1/15 s。其余参数（--speed / --servo-hz / --blend-s / --prompt / r 回初始位等）与 smooth 脚本相同。

运行（以 pi05_ur3_test_lora_h32 为例）：
    cd ur3-neu-dev
    .venv/bin/python ur3_bimanual_inference_approach.py --headless --model-horizon 32 --speed 4
    .venv/bin/python ur3_bimanual_inference_approach.py --headless --model-horizon 32 --speed 4 --slow-speed 0.7 --slow-start-rows 30
"""

import argparse
import dataclasses

from bimanual.config import ApproachSlowdownConfig
from bimanual.runner import run
from bimanual.smooth_cli import add_smooth_args, smooth_run_from_args
from bimanual.smooth_playback_loop import SmoothPlaybackLoop

# A chunk only predicts model_horizon rows ahead of its observation; replanning every 16 rows keeps
# a predicted close visible early enough to slow down at x4 (see docs/bimanual_inference.md).
DEFAULT_REPLAN_ROWS = 16

if __name__ == "__main__":
    d = ApproachSlowdownConfig()
    parser = argparse.ArgumentParser(description="Bimanual UR3 Pi0.5 inference: fast playback that slows before grasps.")
    add_smooth_args(parser)
    parser.set_defaults(replan_rows=DEFAULT_REPLAN_ROWS)
    parser.add_argument("--slow-speed", type=float, default=d.slow_speed,
                        help="playback speed multiple near a grasp (1 = demonstration speed)")
    parser.add_argument("--slow-start-rows", type=float, default=d.slow_start_rows,
                        help="start slowing when the predicted close is this many rows ahead (1 row = 1/15 s demo)")
    parser.add_argument("--slow-full-rows", type=float, default=d.slow_full_rows,
                        help="be at --slow-speed from this many rows before the close")
    parser.add_argument("--speed-slew", type=float, default=d.speed_slew_per_s,
                        help="max change of the speed multiple per second")
    parser.add_argument("--no-model-slowdown", action="store_false", dest="use_model",
                        help="ignore the predicted gripper close")
    parser.add_argument("--no-depth-slowdown", action="store_false", dest="use_depth",
                        help="ignore the wrist D405 distance")
    parser.add_argument("--depth-far-m", type=float, default=d.depth_far_m,
                        help="full speed at or beyond this wrist-camera distance (m)")
    parser.add_argument("--depth-near-m", type=float, default=d.depth_near_m,
                        help="--slow-speed at or within this wrist-camera distance (m)")
    args = parser.parse_args()
    plan = smooth_run_from_args(args)
    approach = ApproachSlowdownConfig(slow_speed=args.slow_speed, slow_start_rows=args.slow_start_rows,
                                      slow_full_rows=args.slow_full_rows, speed_slew_per_s=args.speed_slew,
                                      use_model=args.use_model, use_depth=args.use_depth,
                                      depth_far_m=args.depth_far_m, depth_near_m=args.depth_near_m)
    approach.validate(plan.smooth.speed)
    config = plan.config
    if approach.use_depth:
        cameras = dataclasses.replace(config.cameras,
                                      wrist_depth=dataclasses.replace(config.cameras.wrist_depth, enabled=True))
        config = dataclasses.replace(config, cameras=cameras)
    sources = []
    if approach.use_model:
        sources.append(f"predicted close {approach.slow_start_rows:g}->{approach.slow_full_rows:g} rows")
    if approach.use_depth:
        sources.append(f"wrist depth {approach.depth_far_m * 100:g}->{approach.depth_near_m * 100:g} cm")
    print(f"[Main] approach slowdown x{plan.smooth.speed:g} -> x{approach.slow_speed:g} by {' + '.join(sources)}, "
          f"slew {approach.speed_slew_per_s:g}/s")
    run(config, args.headless,
        lambda cameras, stats, commands: SmoothPlaybackLoop(config, plan.smooth, cameras, stats, commands,
                                                            approach=approach))

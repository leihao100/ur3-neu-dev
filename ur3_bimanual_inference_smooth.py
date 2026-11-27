"""
ur3_bimanual_inference_smooth.py — 双臂 UR3 Pi0.5 推理，加速播放 + 平滑

--speed 4 时动作是示教的 4 倍速（与 stride 4 相同），但不跳行：
- 稠密播放：按 15×speed 行/秒消耗动作块，servoJ 以 --servo-hz（默认 60 Hz）发送，
  每次取游标处的行（非整数行线性插值）。speed 4 + 60 Hz = 每条指令正好一行。
- 换块平滑：切换后 --blend-s 秒内，从仍在继续播放的旧块余弦过渡到新块（位置、速度连续）。
- 预取与对齐按时间计：块剩 --prefetch-lead-s 秒时请求下一块；新块从
  “观测之后经过的时间 × 播放速率”对应的行开始（--no-chunk-align 关闭）。
- 关节限速默认 min(0.75 rad/s × speed, 2.0 rad/s)（--max-joint-speed 覆盖；UR3 前三关节上限 3.14 rad/s）；--servo-lookahead 越大越平滑但滞后越多。
夹爪闭合时：两臂原地保持，等夹爪动作结束（读 0x0201，至少 0.3 s，最长 --grasp-timeout-s）后
用新观测重新推理再继续；--no-grasp-wait 关闭。
其余（按 r 回初始位、窗口/--headless、启动顺序）与其它推理脚本相同。

运行（以 pi05_ur3_test_lora_h32 为例）：
    cd ur3-neu-dev
    .venv/bin/python ur3_bimanual_inference_smooth.py --headless --model-horizon 32 --speed 4
    .venv/bin/python ur3_bimanual_inference_smooth.py --headless --model-horizon 32 --speed 4 --blend-s 0.3 --servo-lookahead 0.15
"""

import argparse

from bimanual.runner import run
from bimanual.smooth_cli import add_smooth_args, smooth_run_from_args
from bimanual.smooth_playback_loop import SmoothPlaybackLoop

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bimanual UR3 Pi0.5 inference: dense sped-up playback with smoothing.")
    add_smooth_args(parser)
    args = parser.parse_args()
    plan = smooth_run_from_args(args)
    run(plan.config, args.headless,
        lambda cameras, stats, commands: SmoothPlaybackLoop(plan.config, plan.smooth, cameras, stats, commands))

"""
ur3_bimanual_inference_velocity.py — 双臂 UR3 推理：pi05_ur3_pick_place_dual_lora（关节速度动作）

该模型（HF LGG100/ur3_pick_place_dual_lora_v1，数据 JingwuLuo/UR3-pick-and-place，30 fps）的动作是
speedJ 关节速度（rad/s）+ 夹爪命令（0 开 / 1 闭），状态里的夹爪是实测开口（0x0202/1000，0.5 = 张开）。
本脚本在 smooth 播放循环上：
- 把每个速度动作块从最后一条指令位置积分成关节位置，再用 servoJ 播放（指令停止时机械臂停住，
  不会像 speedJ 那样保持速度继续运动）；不把输出当作绝对位置；
- 观测里的夹爪用实测开口（后台轮询两只夹爪）；
- 腕部相机按训练分辨率 424x240 采集，俯视 320x240；
- 左臂在训练数据中静止于 LEFT_REST_JOINTS（q99-q01 = 1e-3），偏离 > 0.0005 rad 时不开始推理，
  提示按 r：两臂回初始位（左臂回该姿态）后再按 r 开始；
- 关节限速默认 2.5 rad/s（录制时遥操作的 max_joint_vel）。
其余（--speed / --servo-hz / --blend-s / 夹取等待 / r 回初始位 / 窗口或 --headless）与 smooth 脚本相同。

服务器：
    cd openpi-fintune
    uv run scripts/serve_policy.py policy:checkpoint \
        --policy.config=pi05_ur3_pick_place_dual_lora \
        --policy.dir=<ckpts>/ur3_pick_place_dual_lora_v1/checkpoints/9999
客户端：
    cd ur3-neu-dev
    .venv/bin/python ur3_bimanual_inference_velocity.py --headless --prompt "<训练时的任务提示词>"
    .venv/bin/python ur3_bimanual_inference_velocity.py --headless --prompt "..." --speed 0.5   # 半速试运行
"""

import argparse
import dataclasses

from bimanual.runner import run
from bimanual.smooth_cli import add_smooth_args, smooth_run_from_args
from bimanual.smooth_playback_loop import SmoothPlaybackLoop

DATASET_FPS = 30.0
MODEL_HORIZON = 32
# Left arm joints throughout the training data (norm-stat mean; q99 - q01 = 1e-3 rad).
LEFT_REST_JOINTS = (-1.6580692529678345, -1.6174588203430176, -1.3915396928787231,
                    -1.7034251689910889, 1.5707838535308838, 3.0543622970581055)
LEFT_REST_TOLERANCE_RAD = 0.0005
# Recording teleop limit (params/max_joint_vel) and wrist image size (424x240).
MAX_JOINT_SPEED = 2.5
WRIST_SIZE = (424, 240)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bimanual UR3 inference for joint-velocity checkpoints.")
    add_smooth_args(parser)
    parser.set_defaults(model_horizon=MODEL_HORIZON, speed=1.0, max_joint_speed=MAX_JOINT_SPEED, prompt=None)
    args = parser.parse_args()
    if not args.prompt:
        parser.error("--prompt is required: use a task string from the checkpoint's training data")
    plan = smooth_run_from_args(args, dataset_fps=DATASET_FPS, action_mode="velocity",
                                observe_gripper_opening=True, left_rest_tolerance_rad=LEFT_REST_TOLERANCE_RAD)
    cameras = dataclasses.replace(plan.config.cameras, wrist_capture_width=WRIST_SIZE[0],
                                  wrist_capture_height=WRIST_SIZE[1], wrist_frame_width=WRIST_SIZE[0],
                                  wrist_frame_height=WRIST_SIZE[1])
    left = dataclasses.replace(plan.config.left, home_joints=LEFT_REST_JOINTS)
    config = dataclasses.replace(plan.config, cameras=cameras, left=left)
    print(f"[Main] velocity actions integrated to servoJ targets; left rest pose {LEFT_REST_JOINTS} "
          f"(tolerance {LEFT_REST_TOLERANCE_RAD} rad); wrist images {WRIST_SIZE[0]}x{WRIST_SIZE[1]}")
    run(config, args.headless,
        lambda cameras_, stats, commands: SmoothPlaybackLoop(config, plan.smooth, cameras_, stats, commands))

"""
ur3_bimanual_inference_display.py — 双臂 UR3 + DH AG-105 夹爪，Pi0.5 (pi05_ur3_test_lora) 推理控制 + 实时画面

架构
----
- 主线程    : tkinter 画面显示（Linux Tk 必须在主线程）
- 控制线程  : 连接两台机器人/夹爪 + 推理服务器，15Hz 控制循环（与 ur3-test 数据集帧率一致）
- 摄像头线程: cam_high (RealSense) + 左/右腕部相机
硬件地址见 bimanual/config.py。

运行方式
--------
1. 启动推理服务端：
       cd openpi-fintune
       uv run scripts/serve_policy.py policy:checkpoint \
           --policy.config=pi05_ur3_test_lora \
           --policy.dir=<ckpts>/ur3-test-lora

2. 两台 UR3 示教器上开启 Remote Control 并进入 RUNNING (mode 7)，然后：
       cd ur3-neu-dev
       .venv/bin/python ur3_bimanual_inference_display.py             # 需要图形界面 ($DISPLAY)
       .venv/bin/python ur3_bimanual_inference_display.py --headless  # 无窗口，终端每秒打印统计

频率参数：
    --control-hz 15     控制频率，每步执行一行动作（数据集为 15 Hz；改变即按比例加快/放慢动作）
    --replan-steps 10   每执行几步重新请求一次推理（1–10）

按 r：停止推理 → 两个夹爪张开 (500‰) → 左臂、右臂依次 moveJ 回初始位 → 暂停（可重置场景）；
再按 r：清空旧动作块，继续推理。窗口模式需窗口有焦点；--headless 在本终端直接按键。
Ctrl+C 或关闭窗口停止；程序会等控制线程停止机械臂后再退出。
"""

import argparse

from bimanual.cli_args import add_common_args, run_config_from_args
from bimanual.control_loop import BimanualControlLoop
from bimanual.runner import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bimanual UR3 Pi0.5 inference (pi05_ur3_test_lora).")
    add_common_args(parser)
    args = parser.parse_args()
    config = run_config_from_args(args)
    run(config, args.headless,
        lambda cameras, stats, commands: BimanualControlLoop(config, cameras, stats, commands))

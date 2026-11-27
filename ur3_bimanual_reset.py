"""
ur3_bimanual_reset.py — 双臂 UR3 复位：两个夹爪初始化并张开 (500‰)，左臂、右臂依次 moveJ 回初始位

初始位 = pick3d/home_<arm>.json（scripts/ur3_real.sh sethome 设定；没有该文件时用 bimanual/config.py 的
home_joints）。夹爪张开位置、moveJ 速度与 ur3_bimanual_inference_display.py 的 'r' 相同（bimanual/config.py）。
先只读显示各关节离初始位的距离，回车确认后才开始动。

运行（两台 UR3 处于 RUNNING (mode 7) 且已开启 Remote Control，推理脚本未在运行）：
    cd ur3-neu-dev
    .venv/bin/python ur3_bimanual_reset.py
"""

import dataclasses

import numpy as np
from rtde_receive import RTDEReceiveInterface

from bimanual.arm import UR3Arm
from bimanual.config import DEFAULT_RUN_CONFIG, ArmConfig, RunConfig
from pick3d import arm_home


def with_pick3d_home(config: RunConfig) -> RunConfig:
    """config with each arm's home_joints replaced by pick3d/home_<arm>.json (if present)."""
    arms = {name: dataclasses.replace(getattr(config, name),
                                      home_joints=tuple(float(q) for q in arm_home.get(name)))
            for name in ("left", "right")}
    return dataclasses.replace(config, **arms)


def _print_distance_to_home(arm_config: ArmConfig) -> None:
    receive = RTDEReceiveInterface(arm_config.robot_host)
    try:
        q = np.asarray(receive.getActualQ())
        mode = receive.getRobotMode()
    finally:
        receive.disconnect()
    delta_deg = np.rad2deg(np.asarray(arm_config.home_joints) - q)
    print(f"  {arm_config.name:5s} {arm_config.robot_host}  mode={mode}  "
          f"home - current (deg): [{', '.join(f'{d:+7.2f}' for d in delta_deg)}]  "
          f"max |Δ| = {np.abs(delta_deg).max():.1f}°")


def main(config: RunConfig) -> None:
    print("Distance to home:")
    for arm_config in (config.left, config.right):
        _print_distance_to_home(arm_config)
    input("\nmoveJ is not collision-checked; clear the path and remove objects from the grippers.\n"
          "Press Enter to reset (Ctrl+C to abort) ... ")

    # Construction checks mode 7, connects RTDE control, initializes and opens the gripper.
    left = UR3Arm(config.left)
    try:
        right = UR3Arm(config.right)
    except BaseException:
        left.shutdown()
        raise
    try:
        # One arm at a time, as in the teleop startup home.
        for arm in (left, right):
            print(f"[Reset] moving {arm.name} to home ...", flush=True)
            arm.move_home(config.control)
            print(f"[Reset] {arm.name} at home")
    finally:
        for arm in (left, right):
            arm.shutdown()
    print("[Reset] done")


if __name__ == "__main__":
    main(with_pick3d_home(DEFAULT_RUN_CONFIG))

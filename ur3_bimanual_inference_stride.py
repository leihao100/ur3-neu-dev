"""
ur3_bimanual_inference_stride.py — 双臂 UR3 Pi0.5 推理，块内隔步执行以加快动作

每个动作块只执行第 0、stride、2·stride … 行（例如 horizon 30、stride 3：0, 3, 6, …, 27），
控制频率不变，所以动作按 stride 倍加速。其余与 ur3_bimanual_inference_prefetch.py 相同：
异步预取、时间对齐、换块平滑、按 r 回初始位、窗口/--headless。
--prefetch-lead / --blend-steps / --replan-steps 都按“实际执行的步”计数。

关节限速默认放大为 0.75 rad/s × stride（否则每步变大的关节增量会被限幅缩回，抵消加速），
可用 --max-joint-speed 指定。模型 horizon 用 --model-horizon 指定，必须与服务器的 config 一致
（pi05_ur3_test_lora 为 10，pi05_ur3_test_lora_h32 为 32；不符时第一次推理即报错）。

运行（服务器与两台 UR3 同 ur3_bimanual_inference_display.py）：
    cd ur3-neu-dev
    .venv/bin/python ur3_bimanual_inference_stride.py --headless --stride 2
    .venv/bin/python ur3_bimanual_inference_stride.py --headless --stride 3 --max-joint-speed 1.5
    .venv/bin/python ur3_bimanual_inference_stride.py --headless --model-horizon 32 --stride 3
"""

import argparse
import dataclasses

from bimanual.cli_args import add_common_args, run_config_from_args
from bimanual.config import PrefetchConfig
from bimanual.prefetch_control_loop import PrefetchControlLoop
from bimanual.runner import run

DEFAULT_STRIDE = 2

if __name__ == "__main__":
    defaults = PrefetchConfig()
    parser = argparse.ArgumentParser(description="Bimanual UR3 Pi0.5 inference executing every stride-th chunk row.")
    add_common_args(parser)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE,
                        help="execute chunk rows 0, stride, 2*stride, ... (motion stride times faster)")
    parser.add_argument("--max-joint-speed", type=float, default=None,
                        help="per-joint speed cap in rad/s (default: base cap x stride)")
    parser.add_argument("--prefetch-lead", type=int, default=defaults.prefetch_lead,
                        help="request the next chunk when this many executed steps of the current chunk remain")
    parser.add_argument("--blend-steps", type=int, default=defaults.blend_steps,
                        help="cross-fade the first N executed steps of each new chunk (0 = off)")
    parser.add_argument("--no-chunk-align", action="store_false", dest="chunk_align",
                        help="execute every new chunk from its first strided row instead of skipping elapsed ones")
    args = parser.parse_args()

    config = run_config_from_args(args)
    base_speed = config.control.max_joint_speed_rad_s
    speed = args.max_joint_speed if args.max_joint_speed is not None else base_speed * args.stride
    control = dataclasses.replace(config.control, max_joint_speed_rad_s=speed)
    config = dataclasses.replace(config, control=control)
    prefetch = PrefetchConfig(prefetch_lead=args.prefetch_lead, blend_steps=args.blend_steps,
                              chunk_align=args.chunk_align, stride=args.stride)
    prefetch.validate(config.control)
    print(f"[Main] stride {prefetch.stride}: executing {prefetch.strided_horizon(control.model_horizon)} of each chunk's rows, "
          f"motion x{prefetch.stride}; joint speed cap {speed:.2f} rad/s "
          f"({control.max_joint_step_rad:.4f} rad/step)")
    print(f"[Main] prefetch lead {prefetch.prefetch_lead}, blend {prefetch.blend_steps}, "
          f"chunk align {'on' if prefetch.chunk_align else 'off'}")
    run(config, args.headless,
        lambda cameras, stats, commands: PrefetchControlLoop(config, prefetch, cameras, stats, commands))

"""
ur3_bimanual_inference_prefetch.py — 双臂 UR3 Pi0.5 推理，异步预取下一个动作块

与 ur3_bimanual_inference_display.py 相同的硬件、服务器、按键 (r) 与窗口/--headless，
区别在于动作块边界不再阻塞等待推理（参考 g1-client openpi/main.py）：
- 预取：当前块还剩 --prefetch-lead 步时，取最新观测，在后台线程请求下一块；
- 时间对齐：新块跳过“观测之后已经执行过”的前几步（--no-chunk-align 关闭）；
- 平滑：新块前 --blend-steps 步从上一条指令线性过渡。
统计栏 wait= 为块边界等待推理的时间，stalls= 为超过 5 ms 的块边界数/总块数。

运行（服务器与两台 UR3 同 ur3_bimanual_inference_display.py）：
    cd ur3-neu-dev
    .venv/bin/python ur3_bimanual_inference_prefetch.py --headless
    .venv/bin/python ur3_bimanual_inference_prefetch.py --headless --prefetch-lead 3 --blend-steps 2
"""

import argparse

from bimanual.cli_args import add_common_args, run_config_from_args
from bimanual.config import PrefetchConfig
from bimanual.prefetch_control_loop import PrefetchControlLoop
from bimanual.runner import run

if __name__ == "__main__":
    defaults = PrefetchConfig()
    parser = argparse.ArgumentParser(description="Bimanual UR3 Pi0.5 inference with async chunk prefetch.")
    add_common_args(parser)
    parser.add_argument("--prefetch-lead", type=int, default=defaults.prefetch_lead,
                        help="request the next chunk when this many steps of the current chunk remain")
    parser.add_argument("--blend-steps", type=int, default=defaults.blend_steps,
                        help="cross-fade the first N rows of each new chunk from the last command (0 = off)")
    parser.add_argument("--no-chunk-align", action="store_false", dest="chunk_align",
                        help="execute every new chunk from row 0 instead of skipping elapsed rows")
    args = parser.parse_args()
    config = run_config_from_args(args)
    prefetch = PrefetchConfig(prefetch_lead=args.prefetch_lead, blend_steps=args.blend_steps,
                              chunk_align=args.chunk_align)
    prefetch.validate(config.control)
    print(f"[Main] prefetch lead {prefetch.prefetch_lead}, blend {prefetch.blend_steps}, "
          f"chunk align {'on' if prefetch.chunk_align else 'off'}")
    run(config, args.headless,
        lambda cameras, stats, commands: PrefetchControlLoop(config, prefetch, cameras, stats, commands))

#!/usr/bin/env bash
# Local vision-language model for gpt_pick.py --backend local: vLLM, OpenAI-compatible API on
# 127.0.0.1:8000. Uses ~45 % of the RTX 5090 (weights ~9 GB + KV cache); Ctrl+C stops it.
# VLLM: the vllm executable (default: vllm on PATH).
#   pick3d/serve_qwen.sh                       # Qwen/Qwen3.5-4B
#   MODEL=Qwen/Qwen3-VL-4B-Instruct pick3d/serve_qwen.sh
#   MODEL=Qwen/Qwen3.5-9B GPU_UTIL=0.8 pick3d/serve_qwen.sh
# Qwen3.8-27B + GPT-5.5-distilled LoRA, FP8 (HF dataset LGG100/qwen27-tmp): 28.3 GiB of weights, so it
# takes the whole 5090 and needs the small activation budget below; use it with thinking off.
#   MODEL=/path/to/qwen38-27b-master-full-gpt55-first-recovery-fp8 GPU_UTIL=0.98 \
#     pick3d/serve_qwen.sh --served-model-name qwen38-27b-gpt55 --max-model-len 4096 --max-num-seqs 1 \
#     --max-num-batched-tokens 2048 --enforce-eager --mm-processor-kwargs '{"max_pixels": 1000000}'
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
# No CUDA toolkit (nvcc) on this machine: FlashInfer's JIT sampling kernels cannot be built; the
# PyTorch sampler is fine for our greedy, short answers.
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "${VLLM:-vllm}" serve "$MODEL" \
    --host 127.0.0.1 --port 8000 \
    --gpu-memory-utilization "${GPU_UTIL:-0.45}" \
    --max-model-len 8192 --max-num-seqs 4 \
    --limit-mm-per-prompt '{"image": 1}' \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
    --reasoning-parser qwen3 \
    "$@"

#!/bin/bash
# Every LLM baseline under vLLM (12-06), in the corrected prompt format: Qwen3-8B zero-shot and with four exemplars,
# and two larger open-weight models that were on the data disk, each in both promptings: Mixtral-8x7B-Instruct (AWQ,
# 4 bit) and QwQ-32B (a reasoning model, prompted to answer at once; FP8 weights, because its 62 GB do not fit two
# GPUs otherwise and its 40 attention heads rule out three-way tensor parallelism).  GPU 3 is never used (it computes
# wrong now and then).  A run whose output files exist only redoes the questions given after "--".
# Usage: setsid nohup bash run_large_llm_queue.sh > build/queue_llm_large.out 2>&1 &
T="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
Q8=${ACLOT_ROOT:-/mnt/sda/lixh/ACL_OT}/models/Qwen3-8B
FP8="-- --gpu-mem 0.92 --max-batched-tokens 2048 --max-num-seqs 8 --quant fp8"
PARTS=${PARTS:-}                      # e.g. PARTS="-- --parts claim,token" to redo the first-token scores only
cd "$T/llm" || exit 1
(
  bash run_large_llm.sh --model "$Q8" --gpus 2 $PARTS
  bash run_large_llm.sh --model "$Q8" --tag _fewshot --shots 4 --gpus 2 $PARTS
) > "$T/build/queue_llm_qwen8.log" 2>&1 &
(
  bash run_large_llm.sh --model /mnt/sda/Mixtral-8x7B-Instruct-AWQ --gpus 0,1 --tp 2 $PARTS
  bash run_large_llm.sh --model /mnt/sda/Mixtral-8x7B-Instruct-AWQ --tag _fewshot --shots 4 --gpus 0,1 --tp 2 $PARTS
  bash run_large_llm.sh --model /mnt/sda/QwQ-32B --tag _fewshot --shots 4 --gpus 0,1 --tp 2 --prefill $'</think>\n\n' $FP8 --parts claim,token
  bash run_large_llm.sh --model /mnt/sda/QwQ-32B --gpus 0,1 --tp 2 --prefill $'</think>\n\n' $FP8 --parts claim,token
) > "$T/build/queue_llm_large_models.log" 2>&1 &
wait
echo "all LLM runs finished $(date)" >> "$T/build/queue_llm_large.log"

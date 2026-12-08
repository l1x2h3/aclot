#!/bin/bash
# One LLM baseline that needs vLLM (several GPUs, or AWQ weights): its prompts are built with the project's LLM
# environment (transformers), run with the vLLM environment, in both evidence conditions.
#   bash run_large_llm.sh --model DIR [--tag T] [--shots K] [--tp N] [--gpus 0,1] [--prefill TEXT] [-- vllm_run.py options]
# e.g. bash run_large_llm.sh --model /mnt/sda/QwQ-32B --tag _fewshot --shots 4 --tp 2 --gpus 0,1 --prefill $'</think>\n\n'
# Outputs (next to this script): llm_<model name><tag>_<R|O>.npz, evaluated by token/summarize.py like the others.
set -euo pipefail
MODEL=""; TAG=""; SHOTS=0; TP=1; GPUS=""; PREFILL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --shots) SHOTS=$2; shift 2 ;;
    --tp) TP=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --prefill) PREFILL=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$MODEL" ] && [ -n "$GPUS" ] || { echo "usage: run_large_llm.sh --model DIR --gpus 0,1 [--tag T] [--shots K] [--tp N] [--prefill TEXT] [-- vllm_run.py options]" >&2; exit 2; }
T="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"        # token/
LLMPY=${LLMPY:-/mnt/sda/lixh/venvs/llm/bin/python}          # transformers 4.57: builds the prompts
VLLMPY=${VLLMPY:-/mnt/sda/lixh/venv312/bin/python}          # vLLM 0.27: runs the model
NAME=$(basename "$MODEL")$TAG
cd "$T/llm"
"$LLMPY" llm_baseline.py --model "$MODEL" --shots "$SHOTS" --tag "$TAG" --prefill "$PREFILL" --dump "$T/build/llm_prompts_$NAME.json"
CUDA_VISIBLE_DEVICES=$GPUS "$VLLMPY" vllm_run.py --prompts "$T/build/llm_prompts_$NAME.json" --model "$MODEL" \
  --out "$T/llm/llm_$NAME" --tp "$TP" "$@"

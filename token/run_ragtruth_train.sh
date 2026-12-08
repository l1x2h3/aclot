#!/bin/bash
# In-domain training on RAGTruth (appendix "Transfer to RAGTruth"): the joint model (token head on the spans +
# response-level head) and the response-level head alone, three seeds each, one GPU per seed.
# Usage: setsid nohup bash run_ragtruth_train.sh > build/queue_ragtruth_train.log 2>&1 &
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-/mnt/sda/lixh/venvs/acl_ot/bin/python}
for g in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=$g $PY "$T/ragtruth_train.py" --model joint --seed $g
    CUDA_VISIBLE_DEVICES=$g $PY "$T/ragtruth_train.py" --model claim --seed $g
  ) > "$T/build/ragtruth_train_gpu$g.log" 2>&1 &
done
wait
echo "ragtruth training finished $(date)" >> "$T/build/queue_ragtruth_train.log"

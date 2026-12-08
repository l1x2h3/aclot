#!/bin/bash
# Control for the evidence used in training (reviewer's point: the default trains supported and partially supported
# subclaims on a pool that contains the gold sentence, and only not supported subclaims on the BM25 pool; at test time
# under BM25 every subclaim gets its BM25 pool).  The joint model of the paper trained on the BM25 pool of every
# subclaim (--train-pools bm25), base and large encoder, three seeds.  One GPU per seed; GPU 3 is not used.
# Usage: setsid nohup bash run_pools.sh > build/queue_pools.log 2>&1 &
D="/home/lixh/code/ACL OT/token"
PY=${PY:-/mnt/sda/lixh/venvs/acl_ot/bin/python}          # Python with torch, transformers, sklearn
ACLOT_ROOT=${ACLOT_ROOT:-/mnt/sda/lixh/ACL_OT}          # data and model root
LARGE=$ACLOT_ROOT/models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
cd "$D" || exit 1
J="--model joint --tag _nomin --lambda-min 0 --train-pools bm25"
for g in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=$g $PY train.py $J --seed $g
    CUDA_VISIBLE_DEVICES=$g $PY train.py $J --seed $g --base $LARGE --grad-ckpt ) > "$D/build/queue_pools_gpu$g.log" 2>&1 &
done
wait
echo "all runs finished $(date)" >> "$D/build/queue_pools.log"

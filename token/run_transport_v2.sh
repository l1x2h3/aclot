#!/bin/bash
# The joint model of the paper with a transport loss between the predicted non-support masses and the highlights
# (appendix "A transport formulation of the token loss", function transport_losses in train.py: the exact cost of a
# linear programme per subclaim), three seeds each.
# Base encoder, token loss = transport loss instead of the BCE:
#   ot01    cost 1 between different tokens   (= tau * ||q - h||_1, an L1 loss: no geometry between tokens)
#   otpos   cost |i-j|/T between tokens
#   otemb   cost 1 - cosine of the tokens' encoder states
#   ot01b   the normalised formulation without rejection, 0/1 cost (BCE on subclaims without highlights)
# Base encoder, BCE + transport loss:  otposx, ot01x, otembx
# Large encoder, BCE + transport loss:  otposx_large, ot01x_large
# One GPU per seed; GPU 3 is not used.  Every run writes build/<name>_ep<k>_<R|O>.npz.
# Usage: setsid nohup bash run_transport_v2.sh > build/queue_v2.log 2>&1 &
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-/mnt/sda/lixh/venvs/acl_ot/bin/python}          # Python with torch, transformers, sklearn
ACLOT_ROOT=${ACLOT_ROOT:-/mnt/sda/lixh/ACL_OT}          # data and model root
LARGE=$ACLOT_ROOT/models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
cd "$D" || exit 1
J="--model joint --tag _nomin --lambda-min 0"
B=("--token-loss bce+ot --ot-cost pos" "--token-loss bce+ot --ot-cost 01" "--token-loss ot --ot-cost 01"
   "--token-loss ot --ot-cost pos" "--token-loss ot --ot-cost emb" "--token-loss bce+ot --ot-cost emb"
   "--token-loss ot --ot-cost 01 --ot-balanced")
L=("--token-loss bce+ot --ot-cost pos" "--token-loss bce+ot --ot-cost 01")
for g in 0 1 2; do
  (
    for args in "${B[@]}"; do
      CUDA_VISIBLE_DEVICES=$g $PY train.py $J $args --seed $g
    done
    for args in "${L[@]}"; do
      CUDA_VISIBLE_DEVICES=$g $PY train.py $J $args --seed $g --base $LARGE --grad-ckpt
    done
  ) > "$D/build/queue_v2_gpu$g.log" 2>&1 &
done
wait
echo "all runs finished $(date)" >> "$D/build/queue_v2.log"

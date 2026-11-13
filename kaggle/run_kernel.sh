#!/bin/bash
# Push one kernel folder, wait for it, pull metrics, predictions and the log (not checkpoints).
# Usage: bash kaggle/run_kernel.sh <slug>
cd "$(dirname "$0")/.." || exit 1
ls "/Volumes/Aditya IKO /" >/dev/null || { echo "drive not mounted"; exit 1; }
source env/activate.sh
SLUG=$1; K=adityawahyuwijanarko/$SLUG
# Kaggle allows 2 GPU batch sessions at once: retry the push every 2 min until a slot is free.
for i in $(seq 1 360); do
  r=$(kaggle kernels push -p "kaggle/runs/$SLUG" --accelerator NvidiaTeslaT4 2>&1 | tail -1)
  [[ "$r" == *successfully* ]] && { echo "$(date +%H:%M) $r"; break; }
  [[ $((i % 15)) == 1 ]] && echo "$(date +%H:%M) waiting for a GPU slot: $r"
  sleep 120
done
[[ "$r" == *successfully* ]] || { echo "push failed: $r"; exit 1; }
sleep 30
for i in $(seq 1 720); do
  s=$(kaggle kernels status "$K" 2>&1 | tail -1 | tr '[:upper:]' '[:lower:]')
  [[ $((i % 10)) == 1 ]] && echo "$(date +%H:%M) $s"
  [[ "$s" == *complete* || "$s" == *error* || "$s" == *cancel* ]] && break; sleep 60
done
echo "final: $s"
mkdir -p "results/runs/$SLUG"
kaggle kernels output "$K" -p "results/runs/$SLUG" --file-pattern '(metrics/|preds/|emb/|\.log$)' 2>&1 | tail -2
find "results/runs/$SLUG" -name '._*' -delete

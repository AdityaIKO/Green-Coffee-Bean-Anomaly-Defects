#!/bin/bash
# Wait for an already-pushed kernel to finish, then pull metrics, predictions and the log (no push).
# Usage: bash kaggle/fetch_kernel.sh <slug>
cd "$(dirname "$0")/.." || exit 1
source env/activate.sh
SLUG=$1; K=adityawahyuwijanarko/$SLUG
for i in $(seq 1 720); do
  s=$(kaggle kernels status "$K" 2>&1 | tail -1 | tr '[:upper:]' '[:lower:]')
  [[ "$s" == *complete* || "$s" == *error* || "$s" == *cancel* ]] && break; sleep 60
done
echo "final: $s"
mkdir -p "results/runs/$SLUG"
kaggle kernels output "$K" -p "results/runs/$SLUG" --file-pattern '(metrics/|preds/|emb/|\.log$)' 2>&1 | tail -1
find "results/runs/$SLUG" -name '._*' -delete

#!/bin/bash
# Wait for the dataset, push the timing kernel, wait for it, pull its output.
cd "$(dirname "$0")/.." || exit 1
source env/activate.sh
DS=adityawahyuwijanarko/coffee-shift-crops
K=adityawahyuwijanarko/coffee-shift-timing
for i in $(seq 1 60); do
  s=$(kaggle datasets status "$DS" 2>&1 | tail -1)
  echo "dataset: $s"; [[ "$s" == *ready* ]] && break; sleep 30
done
kaggle kernels push -p kaggle/timing --accelerator NvidiaTeslaT4 2>&1 | tail -2
for i in $(seq 1 120); do
  s=$(kaggle kernels status "$K" 2>&1 | tail -1 | tr '[:upper:]' '[:lower:]')
  echo "kernel: $s"
  [[ "$s" == *complete* || "$s" == *error* || "$s" == *cancel* ]] && break; sleep 60
done
mkdir -p results/timing
kaggle kernels output "$K" -p results/timing 2>&1 | tail -3

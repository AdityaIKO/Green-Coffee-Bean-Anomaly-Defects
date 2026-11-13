#!/bin/bash
# Start lanes G and H (CNN binary retrains with fp32 validation) after the weekly quota reset.
cd "$(dirname "$0")/.." || exit 1
START=1794615000   # 2026-11-14 07:10 WIB
while [[ $(date +%s) -lt $START ]]; do sleep 300; done
source env/activate.sh
echo "$(date +%H:%M) quota: $(kaggle quota | sed -n 3p)"
bash kaggle/queue.sh kaggle/lanes/G.txt &
sleep 5
bash kaggle/queue.sh kaggle/lanes/H.txt
wait
echo "$(date +%H:%M) retrains done"

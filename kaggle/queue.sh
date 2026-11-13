#!/bin/bash
# Run the kernels listed in a lane file one after another (one Kaggle GPU slot per lane).
# The lane file is re-read before each kernel, so lines can be appended while the lane runs.
# A line "END" stops the lane. A line starting with # is skipped. DEADLINE (epoch s) stops new pushes.
# Usage: bash kaggle/queue.sh kaggle/lanes/A.txt <deadline_epoch>
cd "$(dirname "$0")/.." || exit 1
LANE=$1; DEADLINE=${2:-0}; i=1
while true; do
  line=$(sed -n "${i}p" "$LANE")
  if [[ -z "$line" ]]; then sleep 120; continue; fi
  i=$((i + 1))
  [[ "$line" == "END" ]] && { echo "$(date +%H:%M) lane end"; exit 0; }
  [[ "$line" == \#* ]] && continue
  if [[ $DEADLINE -gt 0 && $(date +%s) -gt $DEADLINE ]]; then echo "$(date +%H:%M) past push deadline, skipping $line"; continue; fi
  echo "=== $(date +%H:%M) $line"
  if [[ "$line" == fetch:* ]]; then bash kaggle/fetch_kernel.sh "${line#fetch:}"; else bash kaggle/run_kernel.sh "$line"; fi
done

#!/bin/bash
# Memory guard (Dec 20): if available memory drops below 12 GB, stop the feature-attention runs (run_dl ... fattn
# and feature_importance ... _fattn) before the kernel OOM killer takes down the whole user service.
while true; do
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt 12 ]; then
    echo "$(date +%T) available ${avail} GB, stopping fattn runs"
    pkill -f "stage P"; sleep 5; [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 12 ] && { pkill -f "candidates fattn"; pkill -f "tag _fattn"; }
  fi
  sleep 3
done

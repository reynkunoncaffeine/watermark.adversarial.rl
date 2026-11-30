#!/bin/bash
cd "$(dirname "$0")"
for step in cluster ensemble transfer advtrain sens; do
  python3 run_extras.py $step > ../data/log_extra_$step.txt 2>&1
  echo "$step finished $(date +%T)" >> ../data/extras_progress.txt
done
echo ALLDONE >> ../data/extras_progress.txt

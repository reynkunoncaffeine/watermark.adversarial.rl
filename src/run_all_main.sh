#!/bin/bash
cd "$(dirname "$0")"
for fs in keyed keyfree; do
  for det in LogReg SVM-RBF GradBoost AdaBoost RandomForest; do
    python3 run_main.py $fs $det 5 > ../data/log_main_${fs}_${det}.txt 2>&1
  done
done
echo ALLDONE > ../data/main_done.flag

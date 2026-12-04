#!/bin/bash
cd "$(dirname "$0")/../../.."
D="ml/experiments/實驗8_兩年標籤訓練_考113單年_vs單年標籤"
for m in random_forest extra_trees xgboost_model logistic_regression mlp graphsage graphsage_random_graph gcn; do
  echo "######## $m $(date +%T)"
  .venv/bin/python "$D/$m.py" || echo "FAILED $m"
done
echo "ALL DONE $(date +%T)"

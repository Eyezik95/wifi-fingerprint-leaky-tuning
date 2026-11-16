#!/usr/bin/env bash
# Runs every positioning experiment, the UCI room task, the summary tables and Figure 2 (from the repository root).
# Each job writes results/positioning/<DATASET>_<MODEL>.json and is resumable: completed stages are skipped.
set -euo pipefail
DATA=${DATA:-data}
for ds in UJI TUT HCXY SYL; do
  for m in KNN RF XGB LGBM MLP; do
    python src/positioning.py "$DATA" results/positioning "$ds" "$m"
  done
done
python src/uci.py "$DATA" results/UCI_rooms.json
python src/summarize.py "$DATA" results/positioning results/summary.json
python src/fig_leakage.py results/summary.json figures/fig_leakage_four_datasets.png

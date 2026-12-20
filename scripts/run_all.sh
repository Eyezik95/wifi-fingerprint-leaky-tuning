#!/usr/bin/env bash
# Runs every positioning experiment, the UCI room task, the summary tables, the figures and the leakage analysis (from the repository root).
# Each job writes results/positioning/<DATASET>_<MODEL>.json and is resumable: completed stages are skipped.
set -euo pipefail
DATA=${DATA:-data}
for ds in UJI TUT HCXY SYL; do
  for m in KNN RF XGB LGBM MLP CNNLOC; do
    python src/positioning.py "$DATA" results/positioning "$ds" "$m"
  done
done
python src/uci.py "$DATA" results/UCI_rooms.json
python src/summarize.py "$DATA" results/positioning results/summary.json
python src/fig_leakage.py results/summary.json figures/fig_leakage_four_datasets.png
python src/fig_cdf.py "$DATA" results/positioning figures/fig_error_cdf.png
python src/leak_analysis.py "$DATA" results/leak_analysis.json
python src/leak_survey.py "$DATA" results/leak_survey.json

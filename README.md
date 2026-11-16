# Leaky tuning in Wi-Fi fingerprint indoor localization

Code and results for the paper *Leaky Tuning Distorts Model Selection in Wi-Fi Fingerprint Indoor Localization: A Location-Grouped Comparison of KNN, Tree Ensembles and Neural Networks* (under review).

Most Wi-Fi radio maps contain many repeated scans at each reference point. When hyperparameters are tuned on a random row-level split, near-identical scans of the same location fall on both sides of the split. Internal error estimates then become far too optimistic, and the wrong model can be selected. This repository compares row-level and location-grouped tuning for five model families on four public positioning benchmarks.

![Internal estimate versus test error](figures/fig_leakage_four_datasets.png)

## Main results

Model chosen by lowest internal error under each split, with internal → test mean error (m):

| Dataset | Scans per location | Row-level choice | Location-grouped choice | Change in test error |
| --- | --- | --- | --- | --- |
| UJIIndoorLoc | 20 (median) | KNN, 1.80 → 12.12 | KNN, 8.44 → 9.34 | −23% |
| SODIndoorLoc-HCXY | 30 | KNN, 0.007 → 3.41 | RF, 2.39 → 2.69 | −21% |
| SODIndoorLoc-SYL | 30 | LightGBM, 0.25 → 3.66 | RF, 2.36 → 3.38 | −8% |
| TUT 2017 | 1 (no repeats) | LightGBM, 9.17 → 8.60 | LightGBM, 8.17 → 8.57 | −0.3% |

Mean test error (m) after location-grouped tuning (best in bold):

| Model | UJIIndoorLoc | HCXY | SYL | TUT 2017 |
| --- | --- | --- | --- | --- |
| KNN | **9.34** | **2.65** | 4.44 | 9.19 |
| Random Forest | 10.49 | 2.69 | **3.38** | **8.48** |
| XGBoost | 17.15 | 2.86 | 3.87 | 9.20 |
| LightGBM | 11.65 | 2.89 | 3.93 | 8.57 |
| MLP | 15.00 | 7.15 | 4.25 | 10.07 |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/positioning.py` | Positioning experiments: defaults, row-level tuning and location-grouped tuning for one dataset and model |
| `src/uci.py` | UCI room classification with nested cross-validation |
| `src/summarize.py` | Builds the manuscript tables, the model-selection analysis and Wilcoxon tests |
| `src/fig_leakage.py` | Draws the four-panel leakage figure |
| `scripts/get_data.sh` | Downloads the datasets and verifies their checksums |
| `scripts/run_all.sh` | Runs everything end to end |
| `results/positioning/` | Per-dataset, per-model results (JSON) and seed-averaged test predictions (`.npy`) |
| `results/summary.json`, `results/UCI_rooms.json` | Aggregated results used in the paper |

## Reproducing the results

```bash
pip install -r requirements.txt
bash scripts/get_data.sh      # downloads into ./data and checks MD5 sums
bash scripts/run_all.sh       # a few hours on a 2-core CPU
```

To run a single experiment:

```bash
python src/positioning.py data results/positioning HCXY KNN
```

Each run is resumable: tuned hyperparameters are saved before the final refits, and completed stages are skipped.

## Protocol

- **Preprocessing:** undetected access points (coded +100) are set to −105 dBm. Access points never heard in the training data are removed.
- **Tuning:** 20% of the training partition is held out, either as random rows or as whole reference locations (rounded coordinates plus floor). Search spaces are in `src/positioning.py`. XGBoost and LightGBM use early stopping on the held-out part.
- **Evaluation:** the final model is refit on the full training partition and scored once on the official test partition. Random Forest, XGBoost, LightGBM and the MLP are run with seeds 0–4.

## Datasets

| Dataset | Source |
| --- | --- |
| UJIIndoorLoc | Torres-Sospedra et al., IPIN 2014, https://doi.org/10.1109/IPIN.2014.7275492 |
| TUT 2017 | Lohan et al., *Data* 2(4):32, 2017, https://doi.org/10.3390/data2040032 |
| SODIndoorLoc (HCXY, SYL) | Bi et al., *Satellite Navigation* 3:25, 2022, https://doi.org/10.1186/s43020-022-00086-y |
| UCI Wireless Indoor Localization | https://doi.org/10.24432/C51880 |

The datasets are not redistributed here. `scripts/get_data.sh` fetches them from public GitHub copies of the official releases, and `scripts/CHECKSUMS.md5` lists the exact files used.

## Note on UJIIndoorLoc tree-model results

The paper's UJIIndoorLoc results for Random Forest, XGBoost and LightGBM come from an earlier run with the same protocol. Their predictions were not kept, so `src/summarize.py` reads those numbers from a constant (`OLD_UJI`). Re-running `positioning.py` for these three models produces fresh results that may differ slightly because of the random search order. All other results in the paper are produced by the code here: KNN and MLP on UJIIndoorLoc, all models on TUT, HCXY and SYL, and the UCI room task.

## Citation

Citation details will be added on publication.

## License

MIT. See `LICENSE`.

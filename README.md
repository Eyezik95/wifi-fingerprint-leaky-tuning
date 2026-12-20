# Leaky tuning in Wi-Fi fingerprint indoor localization

Code and results for the paper *Location-Grouped Validation for Wi-Fi Fingerprint Positioning: How Repeated Scans Leak into Model Selection for Classical and Deep Models* (under review).

Most Wi-Fi radio maps contain many repeated scans at each reference point. When hyperparameters are tuned on a random row-level split, near-identical scans of the same location fall on both sides of the split. Internal error estimates then become far too optimistic, and the wrong model can be selected. This repository compares row-level and location-grouped tuning for six model families, including the CNNLoc deep model, on four public positioning benchmarks, and provides a training-free leakage diagnostic.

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
| CNNLoc (re-implementation) | 24.83 | 8.58 | 6.52 | 12.41 |

## Leakage diagnostic

For a 20% internal hold-out, `src/leak_analysis.py` measures how often a held-out fingerprint shares its location with the training part, and the ratio R of 1-NN errors under location-grouped and row-level splits (R ≈ 1: no leakage; R ≫ 1: row-level estimates will be optimistic).

| Dataset | Held-out rows whose location is in training (row split) | Nearest training fingerprint from same location | R |
| --- | --- | --- | --- |
| UJIIndoorLoc | 100% | 77.7% | 5.0 |
| SODIndoorLoc-HCXY | 100% | 98.6% | 72 |
| SODIndoorLoc-SYL | 100% | 84.0% | 13.5 |
| TUT 2017 | 0% | 0% | 1.0 |

`src/leak_survey.py` extends this to ten radio maps (adding SODIndoorLoc all-AP, averaged and CETC331 sheets and UTSIndoorLoc). R ranks them almost exactly by how optimistic row-level validation is (Spearman ρ = 0.985); every map with one fingerprint per location gives R = 1.0.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/positioning.py` | Positioning experiments: defaults, row-level tuning and location-grouped tuning for one dataset and model |
| `src/uci.py` | UCI room classification with nested cross-validation |
| `src/summarize.py` | Builds the manuscript tables, the model-selection analysis and Wilcoxon tests |
| `src/fig_leakage.py` | Draws the four-panel leakage figure |
| `src/fig_cdf.py` | Draws the error-distribution figure |
| `src/deep.py` | CNNLoc re-implementation (PyTorch) with early-stopped training length |
| `src/leak_analysis.py` | Leakage statistics and the 1-NN leakage ratio R |
| `src/leak_survey.py` | Training-free survey of R and 1-NN optimism on ten radio maps |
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
- **Evaluation:** the final model is refit on the full training partition and scored once on the official test partition. Random Forest, XGBoost, LightGBM and the MLP are run with seeds 0–4, CNNLoc with seeds 0–2. CNNLoc keeps the published architecture and optimiser (with a linear output unit) and its training length is chosen by early stopping on the internal hold-out.

## Datasets

| Dataset | Source |
| --- | --- |
| UJIIndoorLoc | Torres-Sospedra et al., IPIN 2014, https://doi.org/10.1109/IPIN.2014.7275492 |
| TUT 2017 | Lohan et al., *Data* 2(4):32, 2017, https://doi.org/10.3390/data2040032 |
| SODIndoorLoc (HCXY, SYL) | Bi et al., *Satellite Navigation* 3:25, 2022, https://doi.org/10.1186/s43020-022-00086-y |
| UCI Wireless Indoor Localization | https://doi.org/10.24432/C51880 |
| UTSIndoorLoc | Song et al., *IEEE Access* 7:110698, 2019, https://doi.org/10.1109/ACCESS.2019.2933921 (files from github.com/XudongSong/CNNLoc-Access) |

The datasets are not redistributed here. `scripts/get_data.sh` fetches them from public GitHub copies of the official releases, and `scripts/CHECKSUMS.md5` lists the exact files used.

## Reproducibility

Every number in the paper is produced by the code here and can be regenerated from the files in `results/`. Hyperparameter search uses fixed random seeds, so re-running `positioning.py` with the pinned library versions should give the stored results or very close to them.

## Citation

Citation details will be added on publication.

## License

MIT. See `LICENSE`.

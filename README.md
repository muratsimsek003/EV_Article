# Replication package

Code for *Investigating charging characteristics of electric vehicles using
artificial intelligence*. Running the five scripts in order reproduces every
number, table and figure in the manuscript from the raw ACN-Data export.

## Data

Place `df_merged.csv` (the raw ACN-Data export, 5,506 sessions x 20 columns)
in a subdirectory named `EV_Article/`, or edit `RAW` at the top of `common.py`.

The export is obtainable from <https://ev.caltech.edu/dataset> with a free API
key. The version analysed here covers 2 January 2020 to 14 September 2021.

## Environment

**Use a virtual environment.** `tensorflow-cpu` 2.21 requires `protobuf >= 6.31`,
which conflicts with `streamlit`, `google-api-core` and `grpcio-status` if those
are installed in the same interpreter. Installing into a fresh venv avoids this
entirely:

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
python -m pip install -r requirements.txt
```

Steps 0-2 and 4-6 need only NumPy, pandas, scikit-learn, SciPy, XGBoost,
LightGBM, SHAP and matplotlib; TensorFlow is required only by `run_deep.py`
(step 3). If you skip the deep-learning models, install everything except
`tensorflow-cpu` and the protobuf conflict does not arise.

Results in the manuscript were produced with Python 3.12.10 on Windows 11,
CPU only (no GPU), on an Intel Core i5-11600KF with 31.8 GB RAM.

## Order of execution

| Step | Script | Produces | Approx. runtime |
|------|--------|----------|-----------------|
| 0 | `verify_leak.py` | the leakage audit of Section 3.1.2 | ~1 min |
| 1 | `run_main.py` | `results_main.json` — tuning, Set A vs Set B, chronological split | ~12 min |
| 2 | `run_stats.py` | `results_stats.json` — 5x2 CV, Friedman, Holm-corrected Wilcoxon | ~4 min |
| 3 | `run_deep.py` | `results_deep.json` — CNN and LSTM, held-out and 5x2 CV | ~10 min |
| 4 | `run_explain.py` | `results_explain.json` — permutation importance and TreeSHAP | ~2 min |
| 5 | `make_tables.py` | `latex_tables.txt` — every table body, ready to paste | seconds |
| 6 | `make_figs.py` | the four figures | ~1 min |

Steps 1-3 must precede 4-6. All scripts are deterministic: `SEED = 42` is fixed
in `common.py` and passed to every estimator and every split.

## What `common.py` guarantees

- **Causality.** Behavioural-history features are computed with `.shift(1)`
  *before* any expanding statistic, so a session never contributes to its own
  features. Cold-start entries fall back to the expanding mean of strictly
  prior sessions, never to the overall dataset mean.
- **No leakage.** `leakage_audit()` is called before every experiment and
  aborts the run if any feature correlates above 0.999 with the target.
- **A single metric definition.** `smape()` returns an *error* in percent.
  Note that the SMAPE helper in the original exploratory notebook returned
  `100 - smape`, i.e. an accuracy; the two conventions must not be mixed.
- **No scaler leakage.** Scaling happens inside a scikit-learn `Pipeline`, so
  the scaler is refitted on the training portion of every CV fold.

## Reproducing the leakage result

`verify_leak.py` reconstructs the discarded feature set and demonstrates that

```
ChargingRate(kW) x ChargingDuration == kWhDelivered
```

holds to 7.1e-15 kWh for 100% of records, and that a Random Forest given both
columns reports RMSE 1.31 kWh / R2 0.986 while the same model without them
reports RMSE 10.63 kWh / R2 0.088. This script is what Section 3.1.2 of the
manuscript reports, and it is included so that reviewers can verify the claim
directly.

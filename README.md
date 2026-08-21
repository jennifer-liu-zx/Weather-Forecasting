# Weather Forecasting: Relative Humidity Prediction

Forecasting relative humidity 1, 6, and 24 hours ahead from historical weather
data, comparing Decision Trees, Random Forest, XGBoost, and LSTM models.

Built for IT1244 (Artificial Intelligence and Society), AY24/25 Semester 2,
National University of Singapore.

## Overview

Given hourly weather readings (temperature, wind speed, pressure, radiation,
cloud cover, etc.), the goal is to predict relative humidity at three
horizons: **1 hour**, **6 hours**, and **24 hours** ahead, using only past
values of the other indicators. Four modelling approaches are compared, in
increasing complexity, to see how much predictive power each adds and how
each holds up as the forecast horizon grows.

## Results

Test-set metrics (relative humidity is normalized to 0–1, so MAE/MSE are on
that scale):

| Horizon | Model | R² | MAE | MSE |
|---|---|---|---|---|
| 1h | Random Forest | 0.804 | 0.0560 | 0.0048 |
| 1h | XGBoost | **0.839** | **0.0489** | **0.0040** |
| 6h | Random Forest | **0.832** | **0.0503** | **0.0041** |
| 6h | XGBoost | 0.702 | 0.0644 | 0.0073 |
| 6h | LSTM (multi-step) | 0.703 | 0.0664* | — |
| 24h | Random Forest | **0.830** | **0.0514** | **0.0042** |
| 24h | XGBoost | 0.528 | 0.0808 | 0.0116 |
| 24h | LSTM (multi-step) | 0.461* | 0.0909* | — |

\* LSTM 6h figure is on the test set; the 24h figure is on the validation
set — the notebook's final 24h test-set cell wasn't captured with output
before submission, and hasn't been re-run since. See
[Known limitations](#known-limitations).

**Takeaway:** Random Forest is the standout. It barely degrades from 1h to
24h (R² stays around 0.80–0.83), while XGBoost and LSTM both lose
significant accuracy at longer horizons. Feature importance pruning was
tried on Random Forest and XGBoost; it gave marginal gains at best and
was skipped for the final 1h models.

Full write-up, including EDA, feature engineering rationale, and
per-model analysis: [`IT1244_Team30_Report.pdf`](IT1244_Team30_Report.pdf).

## Repo structure

```
.
├── code/
│   ├── 1_EDA and Pre-processing.ipynb      # explore data, engineer dummy vars, scale features
│   ├── 2_Decision Tree_Random Forest.ipynb # baseline tree, then tuned Random Forest
│   ├── 3_Decision Tree_XgBoost.ipynb       # lag-window tuning + Optuna-tuned XGBoost
│   └── 4_LSTM.ipynb                        # single-step and multi-step LSTM models
├── data/                                   # not included, see below
│   └── weather_data.csv
├── models/                                 # not included, created by 4_LSTM.ipynb
├── data_source.rtf                         # link to the raw data source
├── IT1244_Team30_Report.pdf                # full written report
└── README_assignment-submission.pdf        # original assignment brief
```

Each notebook after the first reloads and re-preprocesses the raw CSV itself
(they don't depend on each other's outputs) — you can run any one of
`2`, `3`, `4` on its own once the data file is in place.

## Data

The raw data isn't included in this repo (it's not committed — see `data/`
above). It's hourly weather data from
[Oikolab](https://weatherdownloader.oikolab.com/app) (see
[`data_source.rtf`](data_source.rtf)), covering 2010–2021 (100,057 hourly
rows), with columns: `temperature`, `wind_speed`, `mean_sea_level_pressure`,
`surface_solar_radiation`, `surface_thermal_radiation`, `total_cloud_cover`,
`relative_humidity`.

To run the notebooks, download the data from Oikolab and place it at:

```
data/weather_data.csv
```

(one level above `code/`, matching the `pd.read_csv("../data/weather_data.csv")`
calls in each notebook).

## Setup

```bash
pip install -r requirements.txt
```

Then open any notebook in `code/` with Jupyter and run top to bottom.
`4_LSTM.ipynb` additionally expects a `models/` directory one level above
`code/` — it's created automatically the first time you run the "Save
models" cell near the end, and later cells load from it.

## Methodology

1. **EDA & pre-processing** — inspect the data, cap the small number of
   humidity readings above 1.0, add a `date_time` index, check stationarity,
   visualize seasonal trends, and engineer two dummy variables
   (`low_p_dummy` for anomalously low pressure, `day_night_dummy` for solar
   radiation). Continuous features are standardized.
2. **Decision Tree → Random Forest** — start with a shallow, interpretable
   decision tree per horizon, tune it with `GridSearchCV`, then move to
   Random Forest (tuned via `RandomizedSearchCV`) with feature-importance
   pruning.
3. **XGBoost** — same lag-feature pipeline, with the lag window itself
   swept per horizon, then Optuna-tuned gradient boosting evaluated with
   `TimeSeriesSplit` cross-validation.
4. **LSTM** — sequence models over the raw hourly series, tuned with random
   search over lag/sampling-rate/architecture. A second "feature forecaster"
   LSTM is also trained to roll multi-step predictions forward for the 6h
   and 24h horizons.

All models use a chronological (non-shuffled) train/test split, since this
is time-series data.

## Known limitations

This started as a course assignment notebook, not a maintained codebase —
a few things carried over that are worth knowing before you rely on it:

- **Notebooks 1–3 have been verified by actually executing them
  top-to-bottom** (EDA, Random Forest, and XGBoost — including the grid
  search, randomized search, cross-validation, lag-window sweep, and
  Optuna tuning), against a synthetic dataset matching the real schema and
  row count. This confirms the code runs cleanly with no errors — it does
  *not* reproduce the original metrics, since that needs the real Oikolab
  data, which isn't included (see [Data](#data)).
- **The LSTM notebook (`4_LSTM.ipynb`) has not been executed**, only fixed
  by code review. It was developed out of execution order — its saved
  cell numbers jump around non-sequentially, meaning "Restart & Run All"
  was not how it was actually produced — and it depends on TensorFlow,
  which couldn't be reliably installed in the environment available for
  this pass (disk space constraints; multiple install attempts hit real
  failures, including one disk-full event and one corrupted-binary
  install from a near-full disk). The fixes below are sound by inspection
  but unconfirmed by execution.
- **The 24h LSTM test-set evaluation cell has no output** in the saved
  notebook, so the 24h LSTM row above uses the validation-set score
  instead, as noted.

### Bugs fixed in this pass

- `2_Decision Tree_Random Forest.ipynb` loaded the CSV from a hardcoded
  path on one team member's machine (`/Users/shiying/Desktop/...`) instead
  of the relative `../data/weather_data.csv` path used everywhere else —
  fixed, since it made the notebook not run on any other machine.
- `4_LSTM.ipynb` loaded `rh_model`/`feats_model` from disk
  (`../models/*.keras`) in a cell that runs *before* the "Save models"
  cells that create those files — on a fresh run this cell would fail
  with `FileNotFoundError`, since the files it wants don't exist yet at
  that point in the notebook. Both models are already fully trained
  earlier in the same run (`best_model_mae` and `feats_model`), so the
  cell now reuses those directly instead of reloading from disk. (An
  earlier pass at this only fixed the load path to match the save path,
  which didn't address the ordering — this is the actual fix.)
- `4_LSTM.ipynb` computed three of its "MAE" metrics
  (`test_fit_1h_mae`, `test_fit_6h_mae`, `test_fit_24h_mae`) using
  `mean_squared_error` instead of `mean_absolute_error` — apparent
  copy-paste from the MSE line right below each — fixed to use the
  correct function.
- `4_LSTM.ipynb` saved trained models to the current directory
  (`rh_lstm.keras`) but loaded them from `../models/rh_lstm.keras` a few
  cells earlier — the save path now matches the load path, and the
  `models/` directory is created if missing.
- `1_EDA and Pre-processing.ipynb` had a leftover train/test split
  (`train = df_final.iloc[:10000]`, i.e. train on the first ~10% and test
  on the rest) that wasn't used by anything downstream and contradicted
  the 80/20 split described and used everywhere else — fixed to an
  80/20 split for consistency, since it's otherwise a misleading dead
  end for a reader.

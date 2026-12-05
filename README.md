# India AQI Prediction — Next-Day Air Quality Category

Predict tomorrow's air-quality category (Good to Severe) for Indian cities from today's AQI and its recent history — and check the model honestly against the persistence baseline.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro) | CV macro F1 (3-fold) |
|---|---|---|---|---|---|---|
| **RandomForest** | **0.7218** | 0.5125 | 0.4284 | **0.4565** | 0.8613 | **0.5915** |
| LogisticRegression | 0.7057 | 0.5046 | 0.6129 | 0.5439 | — | — |
| DecisionTree | 0.6977 | 0.4405 | 0.5076 | 0.4605 | — | — |

- Test set: **20,481 held-out days** (30 January–30 April 2025, time-based split, never shuffled).
- Persistence baseline (tomorrow = today): **0.7220 accuracy / 0.4836 macro F1** — the model does **not** beat it. Majority-class baseline: **0.4231**.
- Train accuracy 0.9998 vs test 0.7218 — the forest memorises training rows; test and CV are the honest numbers.
- Final live demo in the notebook: **2/3 CORRECT** on three sampled test days (the miss is an off-by-one-band error).
- Honest finding: a lag-and-rolling-mean model adds nothing over persistence on this panel. Full discussion in `REPORT.md`.

## Data

Daily AQI records for Indian cities, 1 April 2022 to 30 April 2025 — **235,785 rows**, 291 areas, 32 states, in `data_aqi.csv`. AQI mean 111.13, median 92, range 3–500; strongly seasonal (January mean 152.39, July 62.84, November 161.12). The modelling panel is 234,912 rows after per-city lag features are built (10 features: AQI value, 1- and 2-day lags, 7-day rolling mean, day-to-day change, yesterday's category and band, month, weekday, station count). **The data file is not shipped in the repository** — place `data_aqi.csv` in the same folder as the notebook to rerun it.

Today's AQI and its own history carry almost 80% of the Random Forest importance (aqi_value 0.2539, aqi_roll7 0.1672, aqi_lag1 0.1645, aqi_lag2 0.1179) — which is why the model cannot beat persistence: it is, in effect, a smoothed version of yesterday's value.

![AQI value distribution](figures/aqi-distribution.png)

![National monthly mean AQI](figures/monthly-mean-aqi.png)

![ROC curves one-vs-rest (RandomForest)](figures/roc-curves.png)

![RandomForest feature importances](figures/feature-importance.png)

## Files

- `43-india-aqi-prediction-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local `data_aqi.csv`, builds per-city lag features, trains three models on a time-based split, and scores them against the persistence baseline.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: AQI distribution, monthly mean AQI, ROC curves, feature importance, last-120-days AQI.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib and scikit-learn. Place `data_aqi.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers. Runtime is a few minutes on the 235,785-row panel.

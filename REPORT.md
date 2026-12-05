# India AQI Prediction — Next-Day Air Quality Category

## 1. Title

India AQI Prediction: Next-Day Air Quality Category from Per-City Lags and Rolling Means, Tested Against the Persistence Baseline

## 2. Abstract

This project predicts **tomorrow's** air-quality category (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) for Indian cities from today's AQI and its recent history. The panel covers 235,785 daily city records from 1 April 2022 to 30 April 2025 (291 areas, 32 states). Per-city features are built from lags (1 and 2 days), a 7-day rolling mean, the day-to-day change, yesterday's category and band, the calendar (month, weekday) and the station count — 10 features in total. The split is time-based, not random: train on all days before 30 January 2025 (214,431 rows), test on the final 90 days, 30 January to 30 April 2025 (20,481 rows).

Random Forest is the best model at test accuracy **0.7218** and macro F1 **0.4565**, with 3-fold cross-validation macro F1 **0.5915** and macro ROC-AUC 0.8613. That headline needs its baseline next to it: the persistence rule — tomorrow's category equals today's — scores **0.7220** accuracy and 0.4836 macro F1 on the same test window, and the majority-class baseline scores 0.4231. The model does **not** beat persistence. It matches a no-model rule that copies yesterday's band, and its macro F1 is worse. The honest finding of this notebook is that a lag-and-rolling-mean model adds nothing over persistence on this panel, and that the CV–test gap (0.5915 vs 0.4565 macro F1) is seasonal drift into the spring test window, where the class mix shifts sharply.

## 3. Gap

Most AQI-category work reports accuracy against chance or against a majority-class baseline, and looks good doing it. That is the wrong comparison for a slow-moving series: AQI changes slowly day to day, so "tomorrow equals today" is a strong baseline that any model must beat, not a curiosity to mention in passing. The earlier version of this notebook reported its model without that comparison front and centre, and it used a random split, which lets the model peek at neighbouring days of the same city.

What was missing was a run that takes persistence seriously: per-city lag features, a strictly time-based split (train on the past, test on the future), and the model scored head-to-head against the persistence rule on the same test window.

## 4. Innovation

The fix is a **time-based split with a persistence head-to-head**:

- **Tomorrow's band, not today's.** The target is the next day's `air_quality_status` for the same city, built by shifting the category one day forward within each area. The model never sees the target day's own AQI.
- **Per-city lags and rolling means.** Features are the AQI value, its 1- and 2-day lags, the 7-day rolling mean, the day-to-day change, yesterday's category code and band, month, weekday and station count — all computed within each area, so no information leaks across cities.
- **A time-based split, no shuffling.** Train is every day before 30 January 2025 (214,431 rows); test is the final 90 days (20,481 rows). The test window is genuinely in the future relative to training.
- **Persistence scored on the same window.** The persistence rule (tomorrow = today) is computed on the identical 20,481 test rows: accuracy 0.7220, macro F1 0.4836. Random Forest scores 0.7218 / 0.4565 — the comparison is explicit, and the model loses it. That negative result is the finding, and it is reported instead of buried.

## 5. Methodology

1. **Load** the local file `data_aqi.csv` (235,785 rows, 9 columns), parsing `date` as a date (day-first).
2. **Explore** the raw panel: shape, columns, dtypes, missing values (`note` is 100% missing and is dropped; every other column is complete), exact-duplicate rows (0), AQI descriptives (mean 111.13, median 92, range 3–500), target balance, AQI by category, by month, by state and by area, dominant pollutants.
3. **Clean**: drop the two constant columns (`unit`, `note`); 0 rows removed, 0 duplicates; 235,785 rows remain.
4. **Build lag features** per area (sorted by area and date): AQI lag 1 and lag 2, 7-day rolling mean, day-to-day change, yesterday's category; target is the next day's category. Drop warm-up rows with missing lags: 234,912 rows remain.
5. **Encode** the six categories in order (Good = 0, Satisfactory = 1, Moderate = 2, Poor = 3, Very Poor = 4, Severe = 5) and the lagged band the same way. Features: `aqi_value`, `aqi_lag1`, `aqi_lag2`, `aqi_roll7`, `aqi_change1`, `number_of_monitoring_stations`, `month`, `weekday`, `status_lag1_code`, `aqi_band_lag1` (10 features).
6. **Split by time**: cutoff 30 January 2025 — train 214,431 rows, test 20,481 rows (30 January to 30 April 2025).
7. **Baselines**: persistence (tomorrow's category = today's, accuracy 0.7220, macro F1 0.4836) and majority class (Satisfactory, accuracy 0.4231).
8. **Train** three models: Logistic Regression (max_iter=1000, class_weight balanced), Decision Tree (max_depth=12, class_weight balanced) and Random Forest (60 trees, class_weight balanced_subsample, seed 42).
9. **Validate** with 3-fold cross-validation on the training set (Random Forest, macro F1) and per-class recall on the test set.
10. **Evaluate** on the 20,481 held-out test days: accuracy, macro precision/recall/F1, macro ROC-AUC (one-vs-rest), classification report, confusion matrix, feature importances. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are daily AQI records for Indian cities, in the local file `data_aqi.csv` (the local copy of the India AQI panel, originally `aqi.csv`). **The data file is not shipped in the repository** — place `data_aqi.csv` in the same folder as the notebook to rerun it.

| Item | Value |
|---|---|
| File | `data_aqi.csv` (not shipped in the repository) |
| Rows as shipped | 235,785 |
| Columns | 9 — `date`, `state`, `area`, `number_of_monitoring_stations`, `prominent_pollutants`, `aqi_value`, `air_quality_status`, `unit`, `note` |
| Date range | 1 April 2022 to 30 April 2025 (1,125 days) |
| Coverage | 291 areas in 32 states |
| AQI value | Mean 111.13, median 92, range 3–500 |
| Missing values | `note` 100% missing (dropped); all other columns 0 |
| Exact-duplicate rows | 0 |
| Rows after cleaning | 235,785 (0 removed) |
| Rows in modelling panel | 234,912 (warm-up rows with missing lags dropped) |
| Target (next-day category) | Satisfactory 88,622 (37.73%), Moderate 77,182 (32.86%), Good 41,878 (17.83%), Poor 21,017 (8.95%), Very Poor 5,660 (2.41%), Severe 553 (0.24%) |
| Train / test split | Time-based, cutoff 30 January 2025 → train 214,431, test 20,481 |

AQI is strongly seasonal: monthly mean AQI peaks in January (152.39) and November (161.12) and bottoms out in July (62.84) and August (65.54). By category, mean AQI is Good 38.68, Satisfactory 74.07, Moderate 138.59, Poor 241.30, Very Poor 336.44, Severe 425.69. PM10 is the dominant pollutant on 111,053 days; days dominated by PM2.5 average the highest AQI (167.84). Severe days are rare — only 553 in the whole panel and 2 in the test window — so per-class scores for Severe rest on almost nothing.

![AQI value distribution](figures/aqi-distribution.png)

![National monthly mean AQI](figures/monthly-mean-aqi.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 20,481)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro, OvR) | CV macro F1 (3-fold) |
|---|---|---|---|---|---|---|
| **RandomForest** | **0.7218** | 0.5125 | 0.4284 | **0.4565** | 0.8613 | **0.5915** |
| LogisticRegression | 0.7057 | 0.5046 | 0.6129 | 0.5439 | — | — |
| DecisionTree | 0.6977 | 0.4405 | 0.5076 | 0.4605 | — | — |

Best model by test accuracy: **RandomForest**. The baselines on the same test window: **persistence 0.7220 accuracy / 0.4836 macro F1; majority class 0.4231 accuracy**. Random Forest matches persistence on accuracy (0.7218 vs 0.7220) and loses on macro F1 (0.4565 vs 0.4836). Logistic Regression has the best macro F1 of the three models (0.5439) but the lowest accuracy among the top two — it spreads predictions across classes more evenly.

### Cross-validation folds (Random Forest, 3-fold, macro F1)

| CV macro F1 per fold | CV mean | CV std |
|---|---|---|
| 0.5934, 0.5800, 0.6010 | 0.5915 | 0.0087 |

### Classification report — RandomForest, test set (n = 20,481)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Good | 0.7514 | 0.5959 | 0.6647 | 2,044 |
| Satisfactory | 0.7267 | 0.7408 | 0.7337 | 8,666 |
| Moderate | 0.7276 | 0.7873 | 0.7563 | 8,669 |
| Poor | 0.5024 | 0.3018 | 0.3771 | 1,024 |
| Very Poor | 0.3667 | 0.1447 | 0.2075 | 76 |
| Severe | 0.0000 | 0.0000 | 0.0000 | 2 |
| **Accuracy** | | | **0.7218** | **20,481** |
| Macro avg | 0.5125 | 0.4284 | 0.4565 | 20,481 |
| Weighted avg | 0.7169 | 0.7218 | 0.7165 | 20,481 |

Confusion matrix (rows true, columns predicted):

|  | Good | Satisfactory | Moderate | Poor | Very Poor | Severe |
|---|---|---|---|---|---|---|
| Good | 1,218 | 792 | 33 | 0 | 1 | 0 |
| Satisfactory | 382 | 6,420 | 1,836 | 28 | 0 | 0 |
| Moderate | 17 | 1,584 | 6,825 | 241 | 2 | 0 |
| Poor | 1 | 37 | 662 | 309 | 15 | 0 |
| Very Poor | 3 | 2 | 24 | 36 | 11 | 0 |
| Severe | 0 | 0 | 0 | 1 | 1 | 0 |

Errors are almost all off-by-one-band: the model confuses neighbouring categories (Good↔Satisfactory, Satisfactory↔Moderate, Moderate↔Poor) and almost never jumps two bands. It never predicts Severe at all — the two Severe test days are both missed.

![ROC curves one-vs-rest (RandomForest)](figures/roc-curves.png)

### Feature importance (RandomForest)

| Feature | Importance |
|---|---|
| aqi_value | 0.2539 |
| aqi_roll7 | 0.1672 |
| aqi_lag1 | 0.1645 |
| aqi_lag2 | 0.1179 |
| aqi_change1 | 0.0956 |
| month | 0.0476 |
| weekday | 0.0448 |
| status_lag1_code | 0.0433 |
| aqi_band_lag1 | 0.0429 |
| number_of_monitoring_stations | 0.0222 |

Today's AQI value and its own history (7-day mean, yesterday, the day before) carry almost 80% of the importance — which is exactly why the model cannot beat persistence: it is, in effect, a smoothed version of yesterday's value.

![RandomForest feature importances](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 3-fold CV on the training set (Random Forest, macro F1): 0.5934, 0.5800, 0.6010 (mean 0.5915, std 0.0087). Test macro F1 is 0.4565 — a CV–test gap of 0.1350. That gap is seasonal drift, not a broken split: the test window (30 January–30 April 2025) has a different class mix from training (Satisfactory 42.31% vs 37.29% in train; Moderate 42.33% vs 31.95%; Poor 5.00% vs 9.32%; Very Poor 0.37% vs 2.60%; Severe 0.01% vs 0.26%). Spring air is cleaner and less variable, so the rare bad-air classes nearly vanish from the test set.
- **Train/test gap:** Random Forest train accuracy 0.9998, test accuracy 0.7218, gap 0.2780; train macro F1 0.9998, test macro F1 0.4565. The forest memorises the training rows — 60 deep trees on 214,431 rows with only 10 features will do that. The honest numbers are the test and CV ones, not the training ones.
- **Overfit / underfit verdict:** overfitting on the training rows (train 0.9998 vs test 0.7218), but the test result itself is stable: CV and test agree that the model is a ~0.72-accuracy, ~0.46–0.59-macro-F1 model, and the model does not beat the persistence baseline on either accuracy or macro F1. The binding limit is the data, not the fit: only two numeric inputs exist (AQI value and station count), everything else is engineered from the series itself, and there is no weather, emissions or traffic information in the file.
- **Honest reading of 0.7218:** the score is real on the 90-day spring test window and its limits are that window's limits. A different season would give different numbers — the old limitation stands: one 90-day holdout, one season. The model is not a forecasting service and must not be used for health advice or public air-quality alerts.

![Last 120 days mean AQI (test window)](figures/last-120-days-aqi.png)

## 9. Final prediction demo

The last notebook cell runs the best model (RandomForest, test accuracy 0.7218) live on 3 randomly sampled held-out test days (seed 42), with the true next-day category next to each prediction:

| Sample | City | Date | Predicted | True | Verdict |
|---|---|---|---|---|---|
| 1 | Karur | 2025-02-23 | Satisfactory | Good | WRONG |
| 2 | Chhal | 2025-04-25 | Satisfactory | Satisfactory | CORRECT |
| 3 | Bilaspur | 2025-02-22 | Satisfactory | Satisfactory | CORRECT |

**Correct: 2 / 3.** The one miss is an off-by-one-band error (Good called Satisfactory), the same error pattern the confusion matrix shows.

## 10. Future plan

1. **Beat persistence, or say so.** Try gradient boosting and a per-city model, and try predicting the AQI value (regression) instead of the band; if nothing beats persistence 0.7220 on the same window, keep reporting that.
2. **More test windows.** Roll the 90-day holdout across seasons (a winter window, a monsoon window) instead of a single spring window, so the numbers stop depending on one season.
3. **Weather features.** Add temperature, wind, humidity and rainfall for each city-day — the file has none, and the model cannot see the drivers of AQI change without them.
4. **Severe-day handling.** Severe days are 0.24% of the panel; a cost-sensitive or threshold-tuned variant should be tested specifically on Poor/Very Poor/Severe recall, since those are the bands that matter for health.
5. **Probabilistic output.** Report the predicted probability per band and a calibration check, instead of a single hard label.
6. **Per-city evaluation.** Report accuracy per city as well as nationally — coverage is uneven (some cities have far fewer than 1,125 days), and a national average hides the thin-history cities.

## 11. References

- India Air Quality Index (AQI) Dataset — daily AQI records for Indian cities, 1 April 2022 to 30 April 2025, 291 areas, 32 states; file `data_aqi.csv`. (Data provenance; the file is not shipped in this repository.)
- Scikit-learn — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, StratifiedKFold cross-validation, classification metrics.
- NumPy / pandas / Matplotlib — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `43-india-aqi-prediction-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data file.
- **File needed in the same folder:** `data_aqi.csv` (235,785 rows, 9 columns). The notebook loads this local file only — no download step and no external data path. The file is not shipped in the repository.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, scikit-learn. Random seeds are fixed (`random_state=42`) for the split, the models and the cross-validation, so a rerun gives the same numbers.
- **Split rule (exact):** per-area lags and rolling means; target is the next day's category; time-based split with cutoff 30 January 2025 — train 214,431 rows, test 20,481 rows (30 January to 30 April 2025).
- **Expected outputs:** Random Forest test accuracy 0.7218 with macro F1 0.4565 and CV macro F1 0.5915; persistence baseline 0.7220 accuracy / 0.4836 macro F1; majority baseline 0.4231; final demo 2/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.

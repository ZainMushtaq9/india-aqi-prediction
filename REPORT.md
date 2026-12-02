# India AQI Prediction — India Air Quality Index (AQI) Dataset
## Complete Report
**Notebook:** `india-aqi-prediction.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42
**What changed in this rebuild:** training and results are identical to the checked baseline — same city-day panel, same lag/rolling features, same 90-day time-based holdout, same HistGradientBoosting settings (max_iter=350, learning_rate=0.06, l2=1.0, class_weight=balanced). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
**No-markdown rebuild (user rule):** the notebook is 40 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end with no errors.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | India Air Quality Index (AQI) Dataset — daily AQI records for Indian cities |
| Model | HistGradientBoostingClassifier (max_iter=350, learning_rate=0.06, l2=1.0, class_weight=balanced, random_state=42) |
| Task | Predict **tomorrow's** AQI category for each city from today's AQI and its recent history (next-day classification, 6 classes) |
| Target | `air_quality_status` next day: Good, Satisfactory, Moderate, Poor, Very Poor, Severe |
| Features (17) | aqi_value, aqi_lag1, aqi_lag3, aqi_lag7, aqi_roll7_mean, aqi_roll14_mean, aqi_roll7_std, stations, month_sin, month_cos, dayofweek, plus 6 one-hot flags for the most common prominent pollutants |
| Baseline for comparison | Persistence — tomorrow's category = today's category |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports, output folders, loads `data/aqi.csv`, parses dates, drops the two constant columns (`unit`, `note`), drops 780 duplicated (area, date) rows, leaving a clean panel of 235,005 rows.
- **Cells 1–30:** EDA 1–30 (see Section 3).
- **Cell 31:** frees the EDA copy.
- **Cell 32:** builds the modelling panel — per-city lags (1, 3, 7 days), 7/14-day rolling means and 7-day rolling std, month sine/cosine, day of week, top-6 pollutant flags; target is the next day's category; warm-up rows dropped.
- **Cell 33:** time-based split — train up to 90 days before the last date, test = final 90 days; fits HistGradientBoosting; persistence predictions from today's category.
- **Cell 34:** model comparison table, classification report, row-normalised confusion matrix.
- **Cell 35:** permutation importance (5 repeats, macro F1, 4,000-row test sample).
- **Cell 36:** 3-fold cross-validation on a 30,000-row training subsample.
- **Cell 37:** ROC curves, one-vs-rest, with macro ROC-AUC.
- **Cell 38:** learning curve (3-fold, macro F1, 20,000-row training subsample).
- **Cell 39:** writes `outputs/models/run_summary.txt`.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | India Air Quality Index (AQI) Dataset |
| Local copy in this repo | `data/aqi.csv` (235,785 rows as shipped) |
| Rows used | **235,005** after cleaning (780 duplicated (area, date) rows dropped; 0 unparseable dates; 2 constant columns dropped) |
| Columns | **9 as shipped** (date, state, area, number_of_monitoring_stations, prominent_pollutants, aqi_value, air_quality_status, unit, note); 7 used after dropping the constant `unit` and `note` columns |
| Date range | **1 April 2022 to 30 April 2025** (1,125 days) |
| Coverage | **291 cities** in **32 states** |
| Target | `air_quality_status`: Good: **41,913 (17.83%)**, Satisfactory: **88,632 (37.71%)**, Moderate: **77,166 (32.84%)**, Poor: **21,094 (8.98%)**, Very Poor: **5,646 (2.40%)**, Severe: **554 (0.24%)** |
| Duplicated rows | 0 exact duplicates; 780 duplicated (area, date) pairs, dropped |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | Time-based, no shuffling: train **212,296** rows (1 Apr 2022 – 29 Jan 2025), test **20,381** rows (final 90 days, 30 Jan – 29 Apr 2025) |
### Features
Date, state, city (area), number of monitoring stations, prominent pollutant(s), AQI value, AQI status. Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| AQI value | 111.08 | 71.46 | 3 | 92 | 500 |
| Monitoring stations | 1.87 | 3.08 | 1 | 1 | 40 |
Mean AQI by status: Good 38.7, Satisfactory 74.0, Moderate 138.6, Poor 241.3, Very Poor 336.4, Severe 425.7 — the status is a direct banding of the AQI value, so today's AQI value almost determines today's status (correlation +0.926 with the status code). The hard part of this task is tomorrow, not today.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 235,785 rows × 9 columns as shipped; dates parse cleanly |
| 2 | First 10 rows | `head(10)` | Real city-day records from April 2025 |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean AQI 111.08, median 92, max 500; stations mean 1.87 |
| 5 | Target balance | Counts, % and bar chart | Satisfactory 37.71% is the largest class; Severe only 0.24% (554 days) |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 exact duplicates; 291 cities, 32 states, 49 pollutant labels, 472 distinct AQI values |
| 8 | Histograms of all features | Histograms | AQI value right-skewed with a long tail to 500; stations concentrated at 1 |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + boxplots | AQI value 10,894 IQR outliers (the high-pollution tail); stations 54,037 (a few multi-station cities vs a mass at 1) |
| 10 | Correlation matrix (numbers) | Full correlation table | AQI value ↔ status code +0.93; stations ↔ status +0.08 |
| 11 | Correlation heatmap | Heatmap of the same matrix | The AQI-value/status link dominates the picture |
| 12 | AQI value distribution by status | Histograms by status | The six bands separate cleanly along AQI value, as the banding defines them |
| 13 | Monitoring stations by status | Boxplots by status | Worse air comes with more stations: mean 1.46 (Good) → 3.73 (Severe) |
| 14 | AQI by month | Boxplots by month | Winter is worst: November mean 161.2, January 152.3, December 150.5; July cleanest at 62.8 |
| 15 | National trend | Daily mean AQI, 30-day rolling mean | A clear yearly cycle — winter peaks, monsoon troughs — repeated every year |
| 16 | Delhi vs national | Delhi daily mean vs national mean | Delhi runs far above the national line almost every day |
| 17 | Top 15 cities by mean AQI | Ranked table + chart | Byrnihat 240.0 worst, then Begusarai 206.7, Delhi 206.4, Greater Noida 201.6 |
| 18 | Pollutant by status | Crosstab + chart | PM2.5 dominates the bad days (14,780 Poor, 4,420 Very Poor, 446 Severe); CO never goes above Moderate |
| 19 | Group means by status | Mean per feature, by status | AQI value rises 38.7 → 425.7 across the six bands |
| 20 | Stations vs AQI value | Scatter, coloured by status | No useful split — station count does not separate the bands |
| 21 | Mean AQI by state | Ranked table + chart | Delhi 206.4 worst, then Jharkhand 164.9, Himachal Pradesh 160.3, Bihar 157.4 |
| 22 | Pollutant counts | Value counts + chart | PM10 on 110,639 days (47%), PM2.5 on 59,492; O3 16,179; CO 12,830 |
| 23 | Monthly mean AQI | Monthly means + chart | Nov 161.2 → Jul 62.8: a ~100-point seasonal swing |
| 24 | AQI by weekday | Mean by weekday + chart | Flat: 110.0–111.8 across all seven days — no weekday effect |
| 25 | Correlation of every feature with status | Ranked table + bar chart | AQI value +0.926; stations +0.078 — only two numeric features exist |
| 26 | Records by year | Counts, mean AQI, cities per year | 2022: 43,287 (mean 114.3); 2023: 77,008 (115.0); 2024: 87,494 (105.7); 2025: 27,216 (112.3, partial year) |
| 27 | Records per city | Top 20 cities by record count | Most cities have the full 1,125 days; Agra, Bengaluru, Chandigarh, Delhi, Howrah, Hyderabad, Jaipur all at 1,125 |
| 28 | Stations by status | Mean/median/count per status | Mean stations rise with worse air (1.46 → 3.73); median is 1 in every band |
| 29 | Worst city-days | Top 10 AQI days | AQI 500 hit at Gadag, Imphal, Ujjain (twice), Vijayawada; Delhi 494 on 18 Nov 2024 |
| 30 | Poor-or-worse share by state | Share of Poor+ days per state | Delhi 46.9% of days Poor or worse; Bihar 27.9%; Tripura 24.0% |
**Main EDA conclusions:** air quality in India is strongly seasonal (winter ~160, monsoon ~63) and strongly geographic (Delhi averages 206, Byrnihat 240). The six status bands are a direct banding of the AQI value, so today's status is trivially known from today's AQI — the modelling task is deliberately next-day prediction, where persistence is the honest baseline to beat. The classes are imbalanced (Severe is 0.24% of days), which is why the model uses balanced class weights and macro F1 is reported alongside accuracy.
---
## 4. Models
| Step | Settings (exactly as the baseline) |
|---|---|
| Features | 17: aqi_value, aqi_lag1, aqi_lag3, aqi_lag7, aqi_roll7_mean, aqi_roll14_mean, aqi_roll7_std, stations, month_sin, month_cos, dayofweek, 6 top-pollutant flags |
| Target | Next day's AQI category (6 classes) |
| Train / test split | Time-based, no shuffling: test = final 90 days of the panel |
| Preprocessing | Per-city lags and rolling statistics; no scaling (tree model) |
| Model | `HistGradientBoostingClassifier(max_iter=350, learning_rate=0.06, l2_regularization=1.0, class_weight="balanced", random_state=42)` |
| Baseline | Persistence: tomorrow's category = today's category |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test set n=20,381, final 90 days: 30 Jan – 29 Apr 2025). The baseline notebook states no accuracy figure in its own text, so there is no figure to match — these are the verified numbers.
| Metric | HistGradientBoosting (verified) | Persistence (verified) |
|---|---|---|
| Test accuracy | **0.7179 (14,631/20,381)** | 0.7238 (14,751/20,381) |
| Macro F1 | **0.5655** | 0.4846 |
| Weighted F1 | 0.7222 | 0.724 |
| Balanced accuracy | **0.6192** | 0.486 |
| ROC-AUC (macro, one-vs-rest) | 0.9175 | — |
Full table: `outputs/tables/model_comparison.csv`.
**Read this honestly:** on plain accuracy the model does **not** beat persistence (0.7179 vs 0.7238) — tomorrow's air usually looks like today's, and simply repeating today's category gets the three big classes right. The model wins where it matters instead: macro F1 **0.5655 vs 0.4846** and balanced accuracy **0.6192 vs 0.486** — it finds far more of the rare Poor and Very Poor days that persistence misses, because persistence by definition never predicts a change. The majority-class baseline (always predict Satisfactory, the most common test class) scores **0.4235** on the test set, so both approaches are far above chance.
Per-class results, HistGradientBoosting (test set, n=20,381):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Good | 0.69 | 0.73 | 0.71 | 2,039 |
| Satisfactory | 0.77 | 0.70 | 0.73 | 8,631 |
| Moderate | 0.74 | 0.75 | 0.75 | 8,618 |
| Poor | 0.38 | 0.61 | 0.47 | 1,015 |
| Very Poor | 0.27 | 0.43 | 0.34 | 76 |
| Severe | 0.33 | 0.50 | 0.40 | 2 |
Full table: `outputs/tables/classification_report.csv`.
The model is good on the three common classes (F1 0.71–0.75) and weak on the rare ones: Poor precision is only 0.38 (most predicted-Poor days are actually Moderate), and Very Poor recall is 0.43. Severe rests on just **2 test days** (1 of 2 found), so its 0.33/0.50/0.40 scores mean almost nothing — do not quote them as a result.
---
## 6. Model validation
### 6.1 3-fold cross-validation (30,000-row training subsample)
`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`, `cross_val_score` on a random 30,000-row subsample of the training set. Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 |
|---|---|---|---|
| Accuracy | 0.6843 | 0.6883 | 0.6908 |
**Mean 0.6878, std 0.0027.** The CV mean (0.6878) sits below the test accuracy (0.7179), so the final-90-days test window was an easier draw than the training subsample; ~0.69 is the more honest expectation for a new 90-day window.
### 6.2 Confusion matrix (test set, n=20,381; rows = true, columns = predicted)
| | Pred Good | Pred Satisfactory | Pred Moderate | Pred Poor | Pred Very Poor | Pred Severe |
|---|---|---|---|---|---|---|
| **True Good** | **1,479** | 519 | 38 | 2 | 1 | 0 |
| **True Satisfactory** | 624 | **6,025** | 1,900 | 77 | 5 | 0 |
| **True Moderate** | 29 | 1,205 | **6,478** | 888 | 18 | 0 |
| **True Poor** | 2 | 28 | 306 | **615** | 63 | 1 |
| **True Very Poor** | 3 | 1 | 12 | 26 | **33** | 1 |
| **True Severe** | 0 | 0 | 0 | 0 | 1 | **1** |
Chart: `outputs/figures/confusion_matrix.png` (row-normalised). Errors are almost all between neighbouring bands (Good↔Satisfactory, Satisfactory↔Moderate, Moderate↔Poor) — the model rarely jumps more than one band, which fits a problem where the classes are ordered bands of one number.
### 6.3 ROC-AUC (one-vs-rest, test set)
Macro ROC-AUC **0.9175**. Chart: `outputs/figures/roc_curve.png`. Clearly better than chance (0.5); the model ranks days well in every class even though its hard 0.5-threshold accuracy is only 0.72.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average F1 is 0.5655 for the model vs 0.4846 for persistence; weighted averages are 0.7222 vs 0.724.
### 6.5 Feature importance (permutation, macro-F1 drop, 4,000-row test sample, 5 repeats)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | aqi_value (today) | 0.3039 |
| 2 | aqi_lag1 | 0.0080 |
| 3 | aqi_roll14_mean | 0.0080 |
| 4 | stations | 0.0056 |
| 5 | aqi_lag3 | 0.0028 |
| 6 | month_cos | 0.0011 |
Today's AQI value carries almost everything (0.3039); every other feature is worth 0.008 or less, and several are slightly negative (shuffling them helps a touch — noise). The model is essentially "today's AQI plus a little history", which is exactly why it struggles to beat persistence on plain accuracy.
### 6.6 Learning curve (HistGradientBoosting, F1 macro, 3-fold, 20,000-row training subsample)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 1,333 | 1.0000 | 0.5398 |
| 4,333 | 1.0000 | 0.5605 |
| 7,333 | 0.9899 | 0.5764 |
| 10,333 | 0.7882 | 0.5949 |
| 13,333 | 0.7438 | 0.5971 |
Validation F1 is still creeping up at the largest size (0.54 → 0.60), while training F1 falls steeply after 7,333 examples (0.99 → 0.74) — with max_iter fixed at 350, the model cannot fit larger samples as tightly. More data of the same kind would probably help a little.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (26 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | AQI status bar chart (Satisfactory largest, Severe smallest) |
| `eda06_missing_values.png` | Missing values per column (none in any column) |
| `eda08_histograms.png` | Histograms of the numeric features |
| `eda09_boxplots.png` | Boxplots of the numeric features |
| `eda11_correlation_heatmap.png` | Correlation heatmap |
| `eda12_aqi_value_by_target.png` | AQI value distribution by status |
| `eda13_number_of_monitoring_stations_box_by_target.png` | Monitoring stations by status |
| `eda14_aqi_by_month.png` | AQI value by month |
| `eda15_national_trend.png` | National daily mean AQI with 30-day rolling mean |
| `eda16_delhi_vs_national.png` | Delhi daily mean AQI vs national mean |
| `eda17_top15_cities.png` | Top 15 cities by mean AQI |
| `eda18_pollutant_by_status.png` | Pollutant mix by status |
| `eda20_number_of_monitoring_stations_vs_aqi_value.png` | Stations vs AQI value, coloured by status |
| `eda21_state_mean_aqi.png` | Mean AQI by state |
| `eda22_pollutant_counts.png` | Days per prominent pollutant |
| `eda23_monthly_mean_aqi.png` | Monthly mean AQI |
| `eda24_aqi_by_weekday.png` | Mean AQI by weekday |
| `eda25_feature_target_corr.png` | Ranked correlation with the status code |
| `eda26_records_by_year.png` | Records and mean AQI by year |
| `eda27_records_per_city.png` | Records per city (top 20) |
| `eda28_stations_by_status.png` | Monitoring stations by status |
| `eda30_poor_plus_share_by_state.png` | Share of Poor-or-worse days by state |
| `confusion_matrix.png` | Confusion matrix, row-normalised (test set) |
| `feature_importance.png` | Permutation importance (macro-F1 drop) |
| `roc_curve.png` | ROC curves, one-vs-rest (test set) |
| `learning_curve.png` | Learning curve (macro F1) |
### Tables — `outputs/tables/` (27 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | AQI status counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per numeric feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_target.csv` | Mean per feature, by status |
| `eda14_monthly_mean_aqi.csv` | Mean AQI by month |
| `eda17_top15_cities.csv` | Top 15 cities by mean AQI |
| `eda18_pollutant_by_status.csv` | Pollutant × status crosstab |
| `eda21_state_mean_aqi.csv` | Mean AQI and record count by state |
| `eda22_pollutant_counts.csv` | Days per prominent pollutant |
| `eda23_monthly_mean_aqi.csv` | Monthly mean AQI |
| `eda24_aqi_by_weekday.csv` | Mean AQI and count by weekday |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with the status code |
| `eda26_records_by_year.csv` | Records, mean AQI and cities per year |
| `eda27_records_per_city_top20.csv` | Top 20 cities by record count |
| `eda28_stations_by_status.csv` | Mean/median stations by status |
| `eda29_worst_city_days.csv` | Top 10 worst city-days |
| `eda30_poor_plus_share_by_state.csv` | Share of Poor-or-worse days by state |
| `model_comparison.csv` | Accuracy, F1, balanced accuracy — model vs persistence |
| `feature_importance.csv` | Permutation importance (macro-F1 drop) |
| `classification_report.csv` | Precision, recall, F1 per class |
| `confusion_matrix.csv` | Confusion matrix counts |
| `cv_table.csv` | 3-fold CV accuracy per fold |
| `roc_auc.csv` | ROC-AUC (macro, one-vs-rest) |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `unique_counts.csv` | Unique values per column |
### Other files in this folder
| File | Content |
|---|---|
| `india-aqi-prediction.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/aqi.csv` | The dataset (235,785 rows as shipped) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The target is tomorrow's band of a slow-moving series.** AQI changes slowly day to day, so persistence (tomorrow = today) is a strong baseline — the model must beat it, not just beat chance.
2. **Severe days are rare.** Only 554 of 235,005 days (0.24%) are Severe, so per-class scores for Severe rest on very few test days and are noisy.
3. **Only two numeric inputs exist.** The raw file has just AQI value and station count; everything else is engineered from lags, rolling windows and the calendar, so the model cannot see weather, emissions or traffic.
4. **City coverage is uneven.** Most cities have the full 1,125 days, but some (e.g. Darbhanga, 256 records) have far fewer, so per-city history is thinner there.
5. **Time-based holdout, one window.** The test set is a single 90-day window (the most recent days); a different season would give different numbers.
6. **No weather or pollutant-concentration features.** The file records only the dominant pollutant's name, not concentrations, so the model cannot use the actual pollutant mix.
7. **Not a forecasting service.** This is a learning / portfolio notebook. It must not be used for health advice or public air-quality alerts.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 43-india-aqi-prediction
# 2. Use the project Python environment (pandas, matplotlib, scikit-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
india-aqi-prediction.ipynb \
--output india-aqi-prediction.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/aqi.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is roughly 25 minutes on the 235,005-row panel, most of it the learning-curve step.
---

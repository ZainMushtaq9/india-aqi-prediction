# India AQI Prediction — India Air Quality Index (AQI) Dataset
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same city-day
panel, same lag/rolling features, same 90-day time-based holdout, same
HistGradientBoosting settings: max_iter=350, learning_rate=0.06, l2=1.0,
class_weight=balanced). Only the variable names were renamed consistently
throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new
models were added and nothing in the training pipeline was changed.
- **Dataset:** India Air Quality Index (AQI) Dataset — 235,005 city-day records after cleaning (235,785 as shipped), 291 cities in 32 states, 1 April 2022 – 30 April 2025, target next day's `air_quality_status` (Good, Satisfactory, Moderate, Poor, Very Poor, Severe)
- **Notebook:** `india-aqi-prediction.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=20,381, final 90 days)
The baseline states no accuracy figure, so these are the verified numbers. On plain accuracy the model does **not** beat persistence (0.7179 vs 0.7238) — but it beats it clearly on macro F1 (0.5655 vs 0.4846) and balanced accuracy (0.6192 vs 0.486), by finding far more of the rare Poor and Very Poor days.
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC (macro OvR) |
|---|---|---|---|---|
| HistGradientBoosting | **0.7179** | 0.6192 | 0.5655 | 0.9175 |
| Persistence (tomorrow = today) | 0.7238 | 0.486 | 0.4846 | — |
Per class, HistGradientBoosting: Good 0.69/0.73/0.71; Satisfactory 0.77/0.70/0.73; Moderate 0.74/0.75/0.75; Poor 0.38/0.61/0.47; Very Poor 0.27/0.43/0.34; Severe 0.33/0.50/0.40 on just 2 test days. Confusion matrix (test, n=20,381): [[1479, 519, 38, 2, 1, 0], [624, 6025, 1900, 77, 5, 0], [29, 1205, 6478, 888, 18, 0], [2, 28, 306, 615, 63, 1], [3, 1, 12, 26, 33, 1], [0, 0, 0, 0, 1, 1]].
3-fold CV (30,000-row training subsample): mean **0.6878**, std 0.0027; fold scores 0.6843, 0.6883, 0.6908. Strongest feature: today's AQI value 0.3039 (permutation importance); everything else is 0.008 or less. Majority-class baseline: 0.4235.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Ranked correlation with target](outputs/figures/eda25_feature_target_corr.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `india-aqi-prediction.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
next-day AQI-category prediction with HistGradientBoosting, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/aqi.csv` — dataset (235,785 rows as shipped)
- `outputs/figures/` — 26 PNG charts
- `outputs/tables/` — 27 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 43-india-aqi-prediction
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
india-aqi-prediction.ipynb \
--output india-aqi-prediction.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in roughly 25 minutes, most of it the learning-curve step, and regenerates `outputs/figures/` and `outputs/tables/`.

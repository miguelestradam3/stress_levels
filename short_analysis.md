# Sleep Health & Lifestyle – Stress Level Prediction

Supervised **regression** project that predicts reported stress level from sleep, lifestyle, demographic, and blood-pressure features.

**Stack:** Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib

## Dataset

`Sleep_health_and_lifestyle_dataset.csv` — 374 rows, target = `Stress Level`.

**Features:** Gender, Age, Occupation, Sleep Duration, Quality of Sleep, Physical Activity Level, BMI Category, Systolic BP, Diastolic BP, Pulse Pressure.

## Workflow

1. **Load & clean** — strip whitespace, parse blood pressure, engineer Pulse Pressure; summary DataFrame.
2. **EDA** — target distribution, boxplots, correlation heatmap; correlations with target as DataFrame.
3. **Split & preprocess** — 80/20 stratified split; median/most-frequent imputation, scaling, one-hot encoding inside a `Pipeline`.
4. **Model comparison** — Dummy, Ridge, Random Forest, Extra Trees (CV MAE table).
5. **Tuning** — GridSearchCV on Extra Trees (`n_estimators`, `max_depth`, `min_samples_leaf`).
6. **Evaluate** — test MAE / RMSE / R² with **bootstrap SE and 95% CI** (1,000 resamples); results in DataFrames.
7. **Diagnostics** — actual vs predicted, residual plots, error-by-level table, permutation importance table + bar chart.
8. **Save** — fitted pipeline → `stress_level_regression_pipeline.joblib`.

## Metrics (re-run notebook for exact numbers)

| Metric | Notes |
|--------|--------|
| Test MAE | Primary metric + SE + 95% CI |
| Test RMSE / R² | Secondary + SE + 95% CI |
| Baseline | Dummy (mean) regressor |
| CV comparison | DataFrame of Dummy / Ridge / RF / Extra Trees |

## Key caveats

- Small dataset (n ≈ 374) → treat scores as exploratory.
- **Quality of Sleep** dominates permutation importance; may partly reflect same-time self-report rather than a true prospective signal.
- Not a clinical or diagnostic tool.

## Reproduce

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
jupyter notebook main.ipynb
```

Random seed is fixed at `42`.

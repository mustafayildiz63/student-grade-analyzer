# Student Grade Analyzer

A Python machine learning project that predicts a student's final math grade
after their first grading period. It compares a median baseline, linear
regression, and Ridge regression on the UCI Student Performance dataset.

## Data

- Dataset: `student-mat.csv` with 395 students.
- Input features: first-period grade (`G1`), weekly study time (`studytime`),
  and past class failures (`failures`).
- Target: final grade (`G3`), on a 0–20 scale.
- The second-period grade (`G2`) and the final grade (`G3`) are excluded
  from the input features.

## Run locally

From the repository root, place `student-mat.csv` at the path expected by
`data.py`, then run:

```bash
python -m pip install numpy pandas scikit-learn
python scaling.py
```

## Evaluation

The dataset was split into 316 training students and 79 validation students
using seed 42. All models were compared on the same five training folds.
`GridSearchCV` selected Ridge's `alpha` using training folds only.
`StandardScaler` was fitted inside each pipeline on each fold's training subset.

| Model | Alpha | CV MAE (mean ± std) | Validation MAE | Validation RMSE |
|---|---:|---:|---:|---:|
| DummyRegressor (median) | — | 3.4303 ± 0.2471 | 3.6962 | 4.7972 |
| LinearRegression | — | 1.9315 ± 0.2380 | 1.6062 | 2.5185 |
| Ridge | 10.0 | 1.9151 ± 0.2407 | 1.6161 | 2.5377 |

## Model choice

Ridge achieved a slightly lower cross-validation MAE on the same folds
used to select `alpha`. Linear regression achieved the lowest MAE on the
79-student validation set, with an average absolute error of about 1.61
grade points. The difference was small, so I chose linear regression for
this version because it had the lower validation error and required no
hyperparameter search.
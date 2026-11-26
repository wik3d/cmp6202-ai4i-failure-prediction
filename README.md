# Predicting machine failure from process sensor data (AI4I 2020)

CMP6202 Artificial Intelligence and Machine Learning, coursework D2. Student **24113510**.
The written report is submitted separately on Moodle. This repository is the codebase it links to in §7, "GitHub link".

A supervised **binary classification** project: predict whether a milling-machine process cycle ends in failure from five sensor
readings and the product quality type, under a 3.4% failure rate. The final model is a tuned random forest on six physics-informed
features. On the held-out test set it reaches **PR-AUC 0.90, F1 0.87, precision 0.96 and recall 0.79**, and it detects every
power and overstrain failure.

## Dataset and licence

| | |
|---|---|
| Name | AI4I 2020 Predictive Maintenance Dataset |
| Source | UCI Machine Learning Repository, dataset 601. <https://archive.ics.uci.edu/dataset/601> |
| DOI | <https://doi.org/10.24432/C5HS5C> |
| Licence | **Creative Commons Attribution 4.0 International (CC BY 4.0)**: academic use permitted with attribution |
| Creator | Matzka, S. (2020) |
| File | `data/raw/ai4i2020.csv`: 10,000 rows × 14 columns, unchanged from the download (SHA-256 `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`) |

## Repository layout

```
data/
  raw/ai4i2020.csv            original download, never modified
  processed/ai4i_clean.csv    IDs dropped, type as ordered category (notebook 01)
  processed/train.csv         80% stratified training split (8,000 rows)
  processed/test.csv          20% locked test split (2,000 rows)
src/ai4i/                     reusable, documented project code
  config.py                   paths, seed, column groups, feature sets
  data.py                     load (BOM-safe), audit, label checks, clean, split, leakage guard
  features.py                 PhysicsFeatures transformer (temp difference, power, strain)
  modelling.py                model zoo, leakage-safe pipelines, cross-validation
  evaluation.py               metrics, threshold selection, figure style
notebooks/
  01_data_audit_and_eda.ipynb         steps 1-6: problem, load, audit, clean, split, EDA
  02_modelling_and_evaluation.ipynb   steps 7-11: baseline, CV comparison, tuning, test, explanation
outputs/
  figures/                    every figure used in the report (fig01-fig08)
  tables/                     every results table as CSV (t01-t13)
  models/final_model.joblib   fitted pipeline + decision thresholds
tests/test_pipeline.py        unit tests for loading, features, split and leakage guard
```

## Reproduce everything

macOS/Linux, Python 3.14 (any recent 3.11+ should work):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
cd notebooks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_data_audit_and_eda.ipynb
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_modelling_and_evaluation.ipynb
```

Notebook 01 must run first, because it writes the processed splits. Notebook 02 takes about 1.5 minutes on an 8-core laptop.
A single seed (`RANDOM_STATE = 42` in `config.py`) fixes every split, model and resampler, so the numbers in the report are
reproduced exactly.

## Using the saved model

```python
import joblib, pandas as pd
bundle = joblib.load("outputs/models/final_model.joblib")
X = pd.DataFrame([{"air_temp_k": 300.1, "process_temp_k": 308.9, "rot_speed_rpm": 1310,
                   "torque_nm": 61.0, "tool_wear_min": 180, "type": "L"}])
p = bundle["pipeline"].predict_proba(X[bundle["inputs"]])[:, 1]
alarm = p >= bundle["threshold_T1"]
```

## References for code

* scikit-learn user guide (Pipelines, ColumnTransformer, GridSearchCV, RandomizedSearchCV, permutation importance):
  Pedregosa et al. (2011), <https://scikit-learn.org/stable/user_guide.html>
* imbalanced-learn pipeline, SMOTE and SMOTETomek: Lemaître, Nogueira and Aridas (2017), <https://imbalanced-learn.org>
* Pipeline structure follows the CMP6202 Week 7 "11-step" workflow and the Week 3 leakage-safe preprocessing lab.

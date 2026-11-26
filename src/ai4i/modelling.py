"""Model zoo, leakage-safe pipelines and cross-validation helpers."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline  # accepts resamplers (SMOTE) as steps
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import PhysicsFeatures

# zero_division=0 stops warnings when a model (e.g. the dummy) predicts no failures.
SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
}


def cv_splitter(n_splits: int = C.CV_FOLDS) -> StratifiedKFold:
    """Stratified folds keep the 3.4% failure rate in every fold."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=C.RANDOM_STATE)


def get_models() -> dict:
    """The candidate algorithms taught in the module, with sensible defaults.

    `class_weight="balanced"` re-weights the loss so each failure counts ~28x a
    normal cycle; KNN and Naive Bayes have no such option.
    """
    rs = C.RANDOM_STATE
    return {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "Gaussian Naive Bayes": GaussianNB(),
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", random_state=rs),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=rs),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=rs
        ),
        "Gradient Boosting (HGB)": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=rs
        ),
    }


def build_pipeline(model, feature_set: str, sampler=None) -> Pipeline:
    """Feature engineering -> scaling/encoding -> (optional resampler) -> model.

    Every step is fitted on the training folds only, so cross-validation scores
    are not inflated by information from the validation fold. A resampler such
    as SMOTE is only applied when the pipeline is *fitted*, never at predict time.
    """
    features = C.FEATURE_SETS[feature_set]
    numeric = [f for f in features if f not in C.CATEGORICAL]
    categorical = [f for f in features if f in C.CATEGORICAL]

    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )
    steps = [("physics", PhysicsFeatures(keep=features)), ("preprocess", preprocess)]
    if sampler is not None:
        steps.append(("resample", sampler))
    steps.append(("model", model))
    return Pipeline(steps)


def compare_models(models: dict, X: pd.DataFrame, y: pd.Series, feature_set: str) -> pd.DataFrame:
    """5-fold stratified CV for each model; returns mean and std of every metric."""
    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        scores = cross_validate(
            build_pipeline(model, feature_set), X, y, cv=cv_splitter(), scoring=SCORING, n_jobs=-1
        )
        row = {"feature_set": feature_set, "model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame, metrics=("pr_auc", "roc_auc", "f1", "recall", "precision")) -> pd.DataFrame:
    """Format mean ± std strings for a compact report table."""
    out = results[["feature_set", "model"]].copy()
    for m in metrics:
        out[m] = results[f"{m}_mean"].map("{:.3f}".format) + " ± " + results[f"{m}_std"].map("{:.3f}".format)
    return out


def oof_scores(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Out-of-fold failure probabilities for threshold selection on training data only."""
    from sklearn.model_selection import cross_val_predict

    return cross_val_predict(pipeline, X, y, cv=cv_splitter(), method="predict_proba", n_jobs=-1)[:, 1]

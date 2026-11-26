"""Unit tests for the parts of the pipeline where a silent bug would invalidate results.

Run from the project root:  .venv/bin/python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai4i import config as C, data as D, modelling as M  # noqa: E402
from ai4i.features import PhysicsFeatures  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return D.clean(D.load_raw())


def test_bom_is_stripped_and_columns_renamed():
    raw = D.load_raw()
    assert raw.columns[0] == "udi"  # would be '﻿UDI' without utf-8-sig
    assert set(C.RENAME_MAP.values()) == set(raw.columns)


def test_physics_features_match_hand_calculation():
    X = pd.DataFrame({"air_temp_k": [300.0], "process_temp_k": [309.5], "rot_speed_rpm": [1500],
                      "torque_nm": [40.0], "tool_wear_min": [100], "type": ["L"]})
    out = PhysicsFeatures().fit_transform(X)
    assert out.loc[0, "temp_diff_k"] == pytest.approx(9.5)
    assert out.loc[0, "power_w"] == pytest.approx(40.0 * 1500 * 2 * np.pi / 60)  # ~6283 W
    assert out.loc[0, "strain_nm_min"] == pytest.approx(4000.0)


def test_documented_failure_rules_hold_for_deterministic_modes(df):
    """HDF and PWF in the file follow the rules in the dataset documentation exactly."""
    eng = PhysicsFeatures().fit_transform(df[C.NUMERIC_RAW])
    hdf_rule = (eng["temp_diff_k"] < 8.6) & (eng["rot_speed_rpm"] < 1380)
    pwf_rule = (eng["power_w"] < 3500) | (eng["power_w"] > 9000)
    assert (hdf_rule.astype(int) == df["hdf"]).all()
    assert (pwf_rule.astype(int) == df["pwf"]).all()


def test_split_is_stratified_and_disjoint(df):
    train, test = D.stratified_split(df)
    assert len(train) == 8000 and len(test) == 2000
    assert train.index.intersection(test.index).empty
    assert abs(train[C.TARGET].mean() - test[C.TARGET].mean()) < 0.001


def test_no_leakage_columns_reach_the_model(df):
    X, _ = D.split_xy(df)
    assert not set(X.columns) & set(C.FAILURE_MODES + C.ID_COLS + [C.TARGET])


@pytest.mark.parametrize("feature_set", list(C.FEATURE_SETS))
def test_pipeline_outputs_expected_feature_count(df, feature_set):
    X, y = D.split_xy(df.iloc[:500])
    pipe = M.build_pipeline(M.get_models()["Logistic Regression"], feature_set).fit(X, y)
    n_numeric = len([f for f in C.FEATURE_SETS[feature_set] if f != "type"])
    assert pipe[:-1].transform(X).shape[1] == n_numeric + 3  # + one-hot L/M/H

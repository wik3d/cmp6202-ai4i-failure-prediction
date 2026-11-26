"""Loading, validating, auditing and splitting the AI4I 2020 dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw(path: Path | str = C.RAW_DATA) -> pd.DataFrame:
    """Read the raw CSV and give the columns snake_case names.

    The UCI file starts with a UTF-8 byte-order mark (BOM). Read with the default
    "utf-8" codec, the first header becomes "\\ufeffUDI" and look-ups on "UDI"
    fail silently, so we use "utf-8-sig", which strips the BOM.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(C.RENAME_MAP) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema - columns not found: {sorted(missing)}")
    return df.rename(columns=C.RENAME_MAP)


def label_consistency(df: pd.DataFrame) -> pd.Series:
    """Classify every row by whether its target agrees with its failure-mode flags.

    Returns a categorical Series with one of:
      * "normal"                - no failure, no mode flagged
      * "failure (mode known)"  - failure with at least one mode flagged
      * "failure, no mode"      - failure label but no mode recorded (unexplained)
      * "RNF, not labelled"     - a random failure flagged but target = 0
    """
    n_modes = df[C.FAILURE_MODES].sum(axis=1)
    y = df[C.TARGET]
    status = np.select(
        [
            (y == 0) & (n_modes == 0),
            (y == 1) & (n_modes > 0),
            (y == 1) & (n_modes == 0),
            (y == 0) & (df["rnf"] == 1),
        ],
        ["normal", "failure (mode known)", "failure, no mode", "RNF, not labelled"],
        default="other",
    )
    return pd.Series(status, index=df.index, name="label_status")


def audit(df: pd.DataFrame) -> pd.DataFrame:
    """Return a one-column table of data-quality checks for the report."""
    status = label_consistency(df)
    checks = {
        "rows": len(df),
        "columns": df.shape[1],
        "missing values (cells)": int(df.isna().sum().sum()),
        "duplicate rows": int(df.duplicated().sum()),
        "duplicate rows ignoring IDs": int(df.drop(columns=C.ID_COLS).duplicated().sum()),
        "unique product IDs": int(df["product_id"].nunique()),
        "failures (target = 1)": int(df[C.TARGET].sum()),
        "failure rate (%)": round(100 * df[C.TARGET].mean(), 2),
        "failures with no recorded mode": int((status == "failure, no mode").sum()),
        "RNF events not labelled as failure": int((status == "RNF, not labelled").sum()),
    }
    return pd.Series(checks, dtype=object, name="value").to_frame()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning decisions justified in the EDA notebook.

    * Drop identifier columns (UDI, Product ID): unique per row, so they carry no
      generalisable signal, and Product ID only repeats the Type letter.
    * Keep the failure-mode flags in the frame for *error analysis only*;
      `split_xy` makes sure they never reach a model (target leakage).
    * Keep all rows and all outliers: no values are missing or impossible, and
      the extreme speed/torque values are exactly where power failures happen.
    * Store `type` as an ordered categorical (L < M < H quality).
    """
    out = df.drop(columns=C.ID_COLS).copy()
    out["type"] = pd.Categorical(out["type"], categories=["L", "M", "H"], ordered=True)
    return out


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 hold-out split, stratified on the target so both parts keep ~3.4% failures."""
    train, test = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.RANDOM_STATE
    )
    return train.sort_index(), test.sort_index()


MODEL_INPUTS = C.NUMERIC_RAW + C.CATEGORICAL


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the sensor inputs X and the target y.

    X always holds the five raw readings + type; each feature set is then built
    *inside* the pipeline by `PhysicsFeatures(keep=...)`. The guard below makes
    it impossible for a failure-mode flag (target leakage) to reach a model.
    """
    assert not set(MODEL_INPUTS) & set(C.FAILURE_MODES + [C.TARGET]), "leakage column in inputs"
    return df[MODEL_INPUTS].copy(), df[C.TARGET].copy()

"""Physics-informed feature engineering as a scikit-learn transformer.

Writing the features as a transformer (rather than adding columns to the
DataFrame once) means they are created *inside* the Pipeline, so the same code
runs in every cross-validation fold, on the test set and at deployment time.

The three features follow the failure mechanisms described for this dataset by
Matzka (2020):
  * temp_diff_k   = process temperature - air temperature      (heat dissipation)
  * power_w       = torque [Nm] x angular speed [rad/s]          (power failure)
  * strain_nm_min = torque [Nm] x tool wear [min]                (overstrain)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RPM_TO_RAD_S = 2 * np.pi / 60


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    """Add physics-derived columns and optionally keep only a chosen subset.

    Parameters
    ----------
    keep : list[str] | None
        Columns to return after the new features are added. ``None`` returns
        every column (raw + engineered).

    The transformer is stateless: ``fit`` learns nothing from the data, so it
    cannot leak information from validation or test rows.
    """

    def __init__(self, keep: list[str] | None = None):
        self.keep = keep

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401 - sklearn API
        required = {"air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"}
        missing = required - set(X.columns)
        if missing:
            raise ValueError(f"PhysicsFeatures needs columns {sorted(missing)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]
        out["power_w"] = out["torque_nm"] * out["rot_speed_rpm"] * RPM_TO_RAD_S
        out["strain_nm_min"] = out["torque_nm"] * out["tool_wear_min"]
        return out[self.keep] if self.keep is not None else out

    def get_feature_names_out(self, input_features=None):
        if self.keep is not None:
            return np.asarray(self.keep, dtype=object)
        return np.asarray(
            list(self.feature_names_in_) + ["temp_diff_k", "power_w", "strain_nm_min"], dtype=object
        )

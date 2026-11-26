"""Project-wide constants: paths, column groups and experiment settings.

Keeping every "magic value" in one place means the notebooks never hard-code
paths or seeds, so the whole experiment can be re-run identically.
"""
from pathlib import Path

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42          # one seed for every split, model and resampler
TEST_SIZE = 0.20           # 80/20 stratified hold-out split
CV_FOLDS = 5               # StratifiedKFold folds used for all model comparison

# ------------------------------------------------------------------------ paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

# ------------------------------------------------------------------- columns
# The raw CSV uses names with spaces and units in brackets; we rename them to
# snake_case once, on load, so code stays readable.
RENAME_MAP = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

TARGET = "machine_failure"
ID_COLS = ["udi", "product_id"]                 # unique per row -> no signal
FAILURE_MODES = ["twf", "hdf", "pwf", "osf", "rnf"]  # recorded AFTER a failure -> leakage
CATEGORICAL = ["type"]                          # product quality: L / M / H
NUMERIC_RAW = ["air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
ENGINEERED = ["temp_diff_k", "power_w", "strain_nm_min"]

# Three candidate feature sets compared in the modelling notebook.
FEATURE_SETS = {
    # A: the five sensor readings + product type, exactly as supplied
    "A_raw": NUMERIC_RAW + CATEGORICAL,
    # B: raw readings plus three physics-informed features
    "B_raw+physics": NUMERIC_RAW + ENGINEERED + CATEGORICAL,
    # C: compact set - each failure mechanism represented once, redundant
    #    raw columns (air/process temperature, torque) removed
    "C_compact": ["rot_speed_rpm", "tool_wear_min"] + ENGINEERED + CATEGORICAL,
}

# Plot colours (validated categorical palette, light mode): slot 1 = normal
# operation, slot 2 = failure, slot 3 = a third series where needed.
COLOUR_NORMAL = "#2a78d6"
COLOUR_FAILURE = "#eb6834"
COLOUR_THIRD = "#1baf7a"
COLOUR_MUTED = "#8a8984"

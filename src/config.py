"""Project-wide constants: paths, seeds, column names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT  # data files currently live in the repo root
OUTPUT_DIR = ROOT / "outputs"  # OOF / test predictions (gitignored)
SUBMISSION_DIR = ROOT / "submissions"

# Reproducibility: one global seed; CV is repeated over CV_SEEDS
SEED = 42
CV_SEEDS = [42, 43, 44]
N_FOLDS = 5

TARGET = "liquidity_stress_next_30d"  # 1 = stressed (positive class)
ID_COL = "ID"

# The 8 profile columns are constant per customer and together identify a customer
PROFILE_COLS = ["arpu", "age", "gender", "region", "smartphone", "segment",
                "earning_pattern", "x_90_d_activity_rate"]
CAT_COLS = ["gender", "region", "smartphone", "segment", "earning_pattern"]
SEGMENT_ORDER = ["LVC", "MVC", "HVC"]

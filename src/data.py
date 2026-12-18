"""Data loading and minimal preparation shared by all experiments."""
import pandas as pd

from .config import CAT_COLS, DATA_DIR, ID_COL, PROFILE_COLS, SEGMENT_ORDER, TARGET


def load_data():
    """Return (train, test) exactly as provided."""
    train = pd.read_csv(DATA_DIR / "Train.csv")
    test = pd.read_csv(DATA_DIR / "Test.csv")
    return train, test


def customer_ids(train, test):
    """Customer id for every row, derived from the 8 profile columns.

    The same customer gets the same id in train and test.
    """
    both = pd.concat([train[PROFILE_COLS], test[PROFILE_COLS]], ignore_index=True)
    codes = both.groupby(PROFILE_COLS, sort=False).ngroup().to_numpy()
    return codes[: len(train)], codes[len(train):]


def feature_columns(df):
    """All columns except the ID and the target (182 raw features)."""
    return [c for c in df.columns if c not in (ID_COL, TARGET)]


def to_category(train, test, cat_cols=CAT_COLS):
    """Cast categorical columns to pandas `category` with one fixed set of levels.

    Levels are identical for train and test (sorted union; `segment` in its natural
    order LVC < MVC < HVC), so the codes never differ between the two files.
    """
    train, test = train.copy(), test.copy()
    for c in cat_cols:
        if c == "segment":
            levels = SEGMENT_ORDER
        else:
            levels = sorted(set(train[c].astype(str)) | set(test[c].astype(str)))
        dtype = pd.CategoricalDtype(categories=levels, ordered=False)
        train[c] = train[c].astype(str).astype(dtype)
        test[c] = test[c].astype(str).astype(dtype)
        assert not train[c].isna().any() and not test[c].isna().any(), f"unmapped level in {c}"
    return train, test

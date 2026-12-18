"""Cross-validation: fixed folds and a model-agnostic runner.

Validation scheme (approved 2026-12-18):
- main:  StratifiedKFold, 5 folds, shuffled, repeated over CV_SEEDS (row level)
- check: StratifiedGroupKFold by customer, same settings
Validation folds keep the natural ~15% / 85% class mix; nothing is rebalanced.
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CV_SEEDS, N_FOLDS


def make_folds(y, groups=None, seeds=CV_SEEDS, n_folds=N_FOLDS):
    """Fold number (0..n_folds-1) for every row, one column per seed.

    groups=None -> row-level StratifiedKFold; otherwise StratifiedGroupKFold.
    """
    y = np.asarray(y)
    folds = pd.DataFrame(index=range(len(y)))
    for seed in seeds:
        if groups is None:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = splitter.split(np.zeros(len(y)), y)
        else:
            splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = splitter.split(np.zeros(len(y)), y, groups)
        col = np.full(len(y), -1)
        for k, (_, va_idx) in enumerate(splits):
            col[va_idx] = k
        assert (col >= 0).all()
        folds[f"seed_{seed}"] = col
    return folds


def run_cv(fit_predict, X, y, X_test, folds, name="model", verbose=True):
    """Run `fit_predict` on every (seed, fold) and collect out-of-fold predictions.

    fit_predict(X_tr, y_tr, X_va, y_va, X_test, seed) -> (va_pred, test_pred, info: dict)

    Returns a dict with:
      fold_scores: one row per (seed, fold): ROC-AUC on the validation fold + info
      oof:         DataFrame, one column per seed (each row predicted once per seed)
      oof_auc:     ROC-AUC of the full out-of-fold predictions, per seed
      test_pred:   test predictions averaged over all seeds and folds
    """
    y = np.asarray(y)
    oof = pd.DataFrame(index=range(len(y)), dtype=float)
    test_sum, n_models, rows = np.zeros(len(X_test)), 0, []
    t0 = time.time()
    for col in folds.columns:
        seed = int(col.split("_")[1])
        oof[col] = np.nan
        for k in sorted(folds[col].unique()):
            tr, va = folds[col].to_numpy() != k, folds[col].to_numpy() == k
            va_pred, test_pred, info = fit_predict(X[tr], y[tr], X[va], y[va], X_test, seed)
            oof.loc[va, col] = va_pred
            test_sum += test_pred
            n_models += 1
            rows.append({"seed": seed, "fold": k, "n_val": int(va.sum()),
                         "val_pos_rate": y[va].mean(), "auc": roc_auc_score(y[va], va_pred), **info})
    fold_scores = pd.DataFrame(rows)
    oof_auc = {c: roc_auc_score(y, oof[c]) for c in oof.columns}
    if verbose:
        print(f"{name}: fold ROC-AUC {fold_scores.auc.mean():.4f} ± {fold_scores.auc.std():.4f} "
              f"({len(fold_scores)} folds) | OOF AUC per seed "
              + ", ".join(f"{v:.4f}" for v in oof_auc.values())
              + f" | {time.time() - t0:.0f}s")
    return {"fold_scores": fold_scores, "oof": oof, "oof_auc": oof_auc, "test_pred": test_sum / n_models}

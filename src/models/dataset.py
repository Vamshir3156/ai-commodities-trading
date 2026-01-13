from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "volume","sentiment_score","text_count","dow","dom","month",
    "lag_1","lag_2","lag_3","lag_5","lag_7","lag_14",
    "ret_1","ret_7","roll_mean_7","roll_std_7",
]
TARGET_COL = "target_next_close"

@dataclass(frozen=True)
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_cols: list[str]

def temporal_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.15) -> Split:
    df = df.sort_values(["symbol","date"]).reset_index(drop=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te = [], [], [], [], [], []
    for _, g in df.groupby("symbol"):
        n = len(g)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train = g.iloc[:n_train]
        val = g.iloc[n_train:n_train+n_val]
        test = g.iloc[n_train+n_val:]
        X_tr.append(train[FEATURE_COLS].to_numpy())
        y_tr.append(train[TARGET_COL].to_numpy())
        X_va.append(val[FEATURE_COLS].to_numpy())
        y_va.append(val[TARGET_COL].to_numpy())
        X_te.append(test[FEATURE_COLS].to_numpy())
        y_te.append(test[TARGET_COL].to_numpy())
    return Split(
        X_train=np.vstack(X_tr), y_train=np.concatenate(y_tr),
        X_val=np.vstack(X_va), y_val=np.concatenate(y_va),
        X_test=np.vstack(X_te), y_test=np.concatenate(y_te),
        feature_cols=list(FEATURE_COLS)
    )

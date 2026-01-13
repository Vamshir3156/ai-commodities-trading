from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import joblib
import tensorflow as tf
from src.utils.paths import MODELS_DIR

@dataclass(frozen=True)
class Forecast:
    model_name: str
    y_pred: np.ndarray

def load_ridge():
    return joblib.load(MODELS_DIR / "ridge.joblib")

def load_lstm():
    return tf.keras.models.load_model(MODELS_DIR / "lstm")

def predict_ridge(X: np.ndarray) -> Forecast:
    m = load_ridge()
    return Forecast("ridge", m.predict(X))

def predict_lstm(X: np.ndarray, window: int = 14) -> Forecast:
    m = load_lstm()
    if len(X) <= window:
        raise ValueError("Need more rows than window")
    Xw = []
    for i in range(window, len(X)):
        Xw.append(X[i-window:i])
    Xw = np.asarray(Xw, dtype=np.float32)
    yp = m.predict(Xw, verbose=0).reshape(-1)
    ypad = np.concatenate([np.full(window, np.nan), yp])
    return Forecast("lstm", ypad)

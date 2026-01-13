from __future__ import annotations
import json
import numpy as np
import tensorflow as tf

from src.models.metrics import rmse, mae, mape
from src.utils.paths import MODELS_DIR, REPORTS_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

def _make_windows(X: np.ndarray, y: np.ndarray, window: int = 14):
    if len(X) <= window:
        raise ValueError("Not enough rows for windowing")
    Xw, yw = [], []
    for i in range(window, len(X)):
        Xw.append(X[i-window:i])
        yw.append(y[i])
    return np.array(Xw, dtype=np.float32), np.array(yw, dtype=np.float32)

def train_lstm(split, window: int = 14, epochs: int = 12, batch_size: int = 64) -> dict:
    Xtr, ytr = _make_windows(split.X_train, split.y_train, window)
    Xva, yva = _make_windows(split.X_val, split.y_val, window)
    Xte, yte = _make_windows(split.X_test, split.y_test, window)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, Xtr.shape[-1])),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch_size, verbose=0, callbacks=cb)

    yva_pred = model.predict(Xva, verbose=0).reshape(-1)
    yte_pred = model.predict(Xte, verbose=0).reshape(-1)

    metrics = {
        "model": "lstm",
        "window": window,
        "epochs": epochs,
        "batch_size": batch_size,
        "rmse_val": rmse(yva, yva_pred),
        "mae_val": mae(yva, yva_pred),
        "mape_val": mape(yva, yva_pred),
        "rmse_test": rmse(yte, yte_pred),
        "mae_test": mae(yte, yte_pred),
        "mape_test": mape(yte, yte_pred),
        "features": split.feature_cols,
    }

    out_dir = MODELS_DIR / "lstm"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir, include_optimizer=False)
    (REPORTS_DIR / "metrics_lstm.json").write_text(json.dumps(metrics, indent=2))
    logger.info("Saved LSTM model: %s", out_dir)
    return metrics

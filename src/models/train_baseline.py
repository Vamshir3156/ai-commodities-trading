from __future__ import annotations
import json
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from src.models.metrics import rmse, mae, mape
from src.utils.paths import MODELS_DIR, REPORTS_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

def train_ridge(split, alpha: float = 2.0) -> dict:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, random_state=7)),
    ])
    model.fit(split.X_train, split.y_train)
    y_val_pred = model.predict(split.X_val)
    y_test_pred = model.predict(split.X_test)

    metrics = {
        "model": "ridge",
        "alpha": alpha,
        "rmse_val": rmse(split.y_val, y_val_pred),
        "mae_val": mae(split.y_val, y_val_pred),
        "mape_val": mape(split.y_val, y_val_pred),
        "rmse_test": rmse(split.y_test, y_test_pred),
        "mae_test": mae(split.y_test, y_test_pred),
        "mape_test": mape(split.y_test, y_test_pred),
        "n_train": int(split.X_train.shape[0]),
        "n_val": int(split.X_val.shape[0]),
        "n_test": int(split.X_test.shape[0]),
        "features": split.feature_cols,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "ridge.joblib")
    (REPORTS_DIR / "metrics_ridge.json").write_text(json.dumps(metrics, indent=2))
    logger.info("Saved model: %s", MODELS_DIR / "ridge.joblib")
    return metrics

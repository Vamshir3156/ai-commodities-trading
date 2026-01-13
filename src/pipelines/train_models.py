from __future__ import annotations
import pandas as pd

from src.models.dataset import temporal_split
from src.models.train_baseline import train_ridge
from src.models.train_lstm import train_lstm
from src.utils.paths import PROCESSED_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

def run(train_lstm_flag: bool = True) -> dict:
    df = pd.read_csv(PROCESSED_DIR / "dataset.csv")
    df["date"] = pd.to_datetime(df["date"])
    split = temporal_split(df)

    results = {}
    results["ridge"] = train_ridge(split, alpha=2.0)

    if train_lstm_flag:
        try:
            results["lstm"] = train_lstm(split, window=14, epochs=12, batch_size=64)
        except Exception as e:
            logger.warning("LSTM training skipped due to error: %s", e)

    return results

if __name__ == "__main__":
    run()

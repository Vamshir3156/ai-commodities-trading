from __future__ import annotations
import pandas as pd

from src.data_ops.ingest import load_raw_prices, load_raw_text
from src.data_ops.clean import clean_prices, clean_text
from src.data_ops.merge import attach_sentiment, merge_prices_and_text
from src.data_ops.validate import validate_schema, validate_values
from src.features.features import finalize
from src.utils.paths import PROCESSED_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

def build() -> pd.DataFrame:
    prices = clean_prices(load_raw_prices())
    text = clean_text(load_raw_text())
    text = attach_sentiment(text)

    merged = merge_prices_and_text(prices, text)
    validate_schema(merged)
    validate_values(merged)

    dataset = finalize(merged)
    out_path = PROCESSED_DIR / "dataset.csv"
    dataset.to_csv(out_path, index=False)
    logger.info("Wrote processed dataset: %s (%d rows)", out_path, len(dataset))
    return dataset

if __name__ == "__main__":
    build()

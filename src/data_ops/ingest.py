from __future__ import annotations
import pandas as pd
from src.utils.paths import RAW_DIR

def load_raw_prices() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "commodity_prices.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

def load_raw_text() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "news_social.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

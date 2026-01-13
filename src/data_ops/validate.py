from __future__ import annotations
import pandas as pd

def validate_schema(df: pd.DataFrame) -> None:
    required = {"date","symbol","close","volume","sentiment_score","text_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

def validate_values(df: pd.DataFrame) -> None:
    if (df["close"] <= 0).any():
        raise ValueError("Found non-positive close values")
    if df["symbol"].isna().any():
        raise ValueError("Found missing symbols")

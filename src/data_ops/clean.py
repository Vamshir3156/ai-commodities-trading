from __future__ import annotations
import pandas as pd

def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["date", "symbol", "close"]).sort_values(["symbol", "date"])
    df["volume"] = df["volume"].fillna(0).astype(int)
    df["close"] = df["close"].astype(float)
    return df

def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["date", "symbol", "text"]).sort_values(["symbol", "date"])
    df["source"] = df["source"].fillna("unknown")
    df["text"] = df["text"].astype(str).str.strip()
    return df

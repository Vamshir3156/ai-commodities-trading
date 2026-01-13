from __future__ import annotations
import pandas as pd

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["dom"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    return df

def add_lag_features(df: pd.DataFrame, lags=(1,2,3,5,7,14)) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["symbol","date"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("symbol")["close"].shift(lag)
    df["ret_1"] = df.groupby("symbol")["close"].pct_change(1)
    df["ret_7"] = df.groupby("symbol")["close"].pct_change(7)
    df["roll_mean_7"] = df.groupby("symbol")["close"].transform(lambda s: s.rolling(7).mean())
    df["roll_std_7"] = df.groupby("symbol")["close"].transform(lambda s: s.rolling(7).std())
    return df

def add_nlp_features(prices: pd.DataFrame, text: pd.DataFrame) -> pd.DataFrame:
    agg = (text.groupby(["symbol","date"])
             .agg(sentiment_score=("sentiment_score","mean"),
                  text_count=("text","count"))
             .reset_index())
    df = prices.merge(agg, on=["symbol","date"], how="left")
    df["sentiment_score"] = df["sentiment_score"].fillna(0.0)
    df["text_count"] = df["text_count"].fillna(0).astype(int)
    return df

def finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_time_features(df)
    df = add_lag_features(df)
    df = df.dropna()
    df["target_next_close"] = df.groupby("symbol")["close"].shift(-1)
    df = df.dropna(subset=["target_next_close"])
    return df

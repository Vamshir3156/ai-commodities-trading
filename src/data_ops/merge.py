from __future__ import annotations
import pandas as pd
from src.features.sentiment import score_series

def attach_sentiment(text_df: pd.DataFrame) -> pd.DataFrame:
    df = text_df.copy()
    df["sentiment_score"] = score_series(df["text"].tolist())
    return df

def merge_prices_and_text(prices: pd.DataFrame, text_df: pd.DataFrame) -> pd.DataFrame:
    from src.features.features import add_nlp_features
    return add_nlp_features(prices, text_df)

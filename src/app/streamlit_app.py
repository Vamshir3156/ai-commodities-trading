from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.dataset import FEATURE_COLS
from src.models.predict import predict_ridge, predict_lstm
from src.utils.paths import PROCESSED_DIR, REPORTS_DIR

st.set_page_config(page_title="AI in Commodities Trading", layout="wide")

st.title("AI in Commodities Trading")
st.caption("Forecast commodity prices + visualize NLP sentiment signals (sample data included).")

dataset_path = PROCESSED_DIR / "dataset.csv"
if not dataset_path.exists():
    st.warning("Processed dataset not found. Run: `python -m src.pipelines.run_all`")
    st.stop()

df = pd.read_csv(dataset_path)
df["date"] = pd.to_datetime(df["date"])

symbols = sorted(df["symbol"].unique().tolist())
sym = st.sidebar.selectbox("Commodity", symbols, index=0)

model_choice = st.sidebar.selectbox("Model", ["ridge", "lstm (if trained)"], index=0)
show_text = st.sidebar.checkbox("Show example news/social texts", value=True)

g = df[df["symbol"] == sym].sort_values("date").reset_index(drop=True)

# KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Last Close", f"{g['close'].iloc[-1]:.2f}")
col2.metric("7D Return", f"{(g['close'].iloc[-1]/g['close'].iloc[-8]-1)*100:.2f}%")
col3.metric("Sentiment (last day)", f"{g['sentiment_score'].iloc[-1]:+.3f}")
col4.metric("Text Count (last day)", int(g['text_count'].iloc[-1]))

# Forecast
X = g[FEATURE_COLS].to_numpy()
if model_choice.startswith("ridge"):
    fc = predict_ridge(X).y_pred
    g["forecast_next_close"] = fc
else:
    try:
        fc = predict_lstm(X, window=14).y_pred
        g["forecast_next_close"] = fc
    except Exception:
        st.info("LSTM model not available (or not trained). Falling back to ridge.")
        fc = predict_ridge(X).y_pred
        g["forecast_next_close"] = fc

fig = go.Figure()
fig.add_trace(go.Scatter(x=g["date"], y=g["close"], name="Close"))
fig.add_trace(go.Scatter(x=g["date"], y=g["forecast_next_close"], name="Forecast (next close)", line=dict(dash="dot")))
fig.update_layout(height=420, margin=dict(l=10,r=10,t=40,b=10), xaxis_title="Date", yaxis_title="Price")
st.plotly_chart(fig, use_container_width=True)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=g["date"], y=g["sentiment_score"], name="Sentiment"))
fig2.update_layout(height=260, margin=dict(l=10,r=10,t=40,b=10), xaxis_title="Date", yaxis_title="Sentiment")
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Model Metrics")
mfiles = ["metrics_ridge.json", "metrics_lstm.json"]
metrics = []
for mf in mfiles:
    p = REPORTS_DIR / mf
    if p.exists():
        metrics.append(json.loads(p.read_text()))
if metrics:
    st.dataframe(pd.DataFrame(metrics))
else:
    st.info("No metrics found yet. Run the training pipeline.")

if show_text:
    raw_text_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "news_social.csv"
    if raw_text_path.exists():
        tdf = pd.read_csv(raw_text_path)
        tdf["date"] = pd.to_datetime(tdf["date"])
        tdf = tdf[tdf["symbol"] == sym].sort_values("date", ascending=False).head(15)
        st.subheader("Latest News/Social Samples")
        st.dataframe(tdf[["date","source","text"]], use_container_width=True)

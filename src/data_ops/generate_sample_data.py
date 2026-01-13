from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from src.utils.paths import RAW_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

COMMODITIES = [
    ("WTI_CRUDE", 78.0),
    ("GOLD", 1950.0),
    ("NAT_GAS", 2.8),
]

POS_WORDS = ["beats", "surge", "record", "bullish", "strong", "upgrade", "rally", "tight", "demand"]
NEG_WORDS = ["miss", "plunge", "crash", "bearish", "weak", "downgrade", "selloff", "glut", "risk"]

SOCIAL_TEMPLATES = [
    "Traders are {sent} on {symbol} after {event}",
    "{symbol} looks {sent} — {event}",
    "My take: {symbol} is {sent} because {event}",
]

NEWS_TEMPLATES = [
    "{symbol} {verb} as {event}",
    "Analysts turn {sent} on {symbol} amid {event}",
    "{symbol} faces {sent} outlook due to {event}",
]

EVENTS = [
    "OPEC meeting headlines",
    "unexpected inventory draw",
    "inflation data print",
    "strong jobs report",
    "geopolitical tensions",
    "refinery maintenance season",
    "central bank guidance",
    "shipping disruptions",
    "weather-driven demand",
]

def _regime_vol(day: int) -> float:
    if day < 90:
        return 0.6
    if day < 180:
        return 1.2
    if day < 270:
        return 0.9
    return 1.5

def generate_prices(start: datetime, days: int = 365) -> pd.DataFrame:
    rows = []
    for symbol, base in COMMODITIES:
        price = base
        for i in range(days):
            dt = start + timedelta(days=i)
            seasonal = 0.6 * math.sin(2 * math.pi * i / 30.0) + 0.3 * math.sin(2 * math.pi * i / 7.0)
            drift = 0.001 * (i - days/2) / days
            vol = _regime_vol(i)
            shock = np.random.normal(0, vol)
            price = max(0.01, price * (1 + drift) + seasonal + shock)
            volume = max(1, int(np.random.lognormal(mean=11, sigma=0.3)))
            rows.append({"date": dt.date().isoformat(), "symbol": symbol, "close": float(price), "volume": volume})
    return pd.DataFrame(rows)

def generate_text_signals(start: datetime, days: int = 365) -> pd.DataFrame:
    rows = []
    for i in range(days):
        dt = start + timedelta(days=i)
        for symbol, _ in COMMODITIES:
            event = random.choice(EVENTS)
            is_pos = random.random() > 0.48
            sent = "bullish" if is_pos else "bearish"
            verb = random.choice(POS_WORDS if is_pos else NEG_WORDS)
            tpl = random.choice(NEWS_TEMPLATES if random.random() > 0.5 else SOCIAL_TEMPLATES)
            text = tpl.format(symbol=symbol, sent=sent, verb=verb, event=event)
            source = "news" if tpl in NEWS_TEMPLATES else "social"
            rows.append({"date": dt.date().isoformat(), "symbol": symbol, "source": source, "text": text})
    return pd.DataFrame(rows)

def main() -> None:
    random.seed(7)
    np.random.seed(7)
    start = datetime.utcnow() - timedelta(days=365)
    prices = generate_prices(start, days=365)
    texts = generate_text_signals(start, days=365)

    prices_path = RAW_DIR / "commodity_prices.csv"
    texts_path = RAW_DIR / "news_social.csv"
    prices.to_csv(prices_path, index=False)
    texts.to_csv(texts_path, index=False)

    logger.info("Wrote %s (%d rows)", prices_path, len(prices))
    logger.info("Wrote %s (%d rows)", texts_path, len(texts))

if __name__ == "__main__":
    main()

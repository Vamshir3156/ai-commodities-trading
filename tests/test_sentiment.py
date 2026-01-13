from src.features.sentiment import score_text

def test_sentiment_positive():
    r = score_text("GOLD surge bullish upgrade demand")
    assert r.score > 0

def test_sentiment_negative():
    r = score_text("WTI_CRUDE crash bearish downgrade risk")
    assert r.score < 0

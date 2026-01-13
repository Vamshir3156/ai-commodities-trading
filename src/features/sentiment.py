from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Iterable

POS = {
    "beats","surge","record","bullish","strong","upgrade","rally","tight","demand",
    "draw","optimism","rebound","support"
}
NEG = {
    "miss","plunge","crash","bearish","weak","downgrade","selloff","glut","risk",
    "oversupply","fear","pressure","slump"
}

TOKEN_RE = re.compile(r"[a-zA-Z_]+")

@dataclass(frozen=True)
class SentimentResult:
    score: float
    pos: int
    neg: int
    total: int

def score_text(text: str) -> SentimentResult:
    tokens = [t.lower() for t in TOKEN_RE.findall(text or "")]
    pos = sum(1 for t in tokens if t in POS)
    neg = sum(1 for t in tokens if t in NEG)
    total = max(1, len(tokens))
    score = (pos - neg) / (pos + neg + 3)
    return SentimentResult(score=float(score), pos=pos, neg=neg, total=total)

def score_series(texts: Iterable[str]) -> list[float]:
    return [score_text(t).score for t in texts]

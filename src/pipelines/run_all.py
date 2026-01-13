from __future__ import annotations
from src.pipelines.build_dataset import build
from src.pipelines.train_models import run as train
from src.utils.logging import get_logger

logger = get_logger(__name__)

def main() -> None:
    logger.info("Building dataset...")
    build()
    logger.info("Training models...")
    res = train(train_lstm_flag=True)
    logger.info("Done. Models trained: %s", ", ".join(res.keys()))

if __name__ == "__main__":
    main()

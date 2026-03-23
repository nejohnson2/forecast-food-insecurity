"""Script 03: Train XGBoost model with temporal cross-validation.

Usage:
    python scripts/03_train_model.py          # Full run
    python scripts/03_train_model.py --dev     # Dev run
"""

import logging
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.modeling.evaluate import evaluate_and_save
from src.modeling.importance import compute_importance
from src.modeling.train import train_model
from src.utils import load_parquet, parse_dev_flag, setup_logging

logger = logging.getLogger(__name__)


def main():
    dev = parse_dev_flag()
    setup_logging("03_train_model")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("MODEL TRAINING — %s mode", "DEV" if dev else "FULL")
    logger.info("=" * 60)

    # Load panel
    suffix = "_dev" if dev else ""
    panel_path = config.get_path("panels") / f"panel{suffix}.parquet"
    panel = load_parquet(panel_path, coerce_numeric=True)

    if panel is None:
        logger.error("Panel not found at %s. Run 02_process_data.py first.", panel_path)
        sys.exit(1)

    # Train
    model, metrics = train_model(panel, config)

    # Evaluate
    evaluate_and_save(panel, model, config)

    # Feature importance
    compute_importance(panel, model, config)

    logger.info("Training complete. Metrics: %s", metrics)


if __name__ == "__main__":
    main()

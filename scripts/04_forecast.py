"""Script 04: Generate 6-month-ahead forecasts.

Usage:
    python scripts/04_forecast.py          # Full run
    python scripts/04_forecast.py --dev     # Dev run
"""

import logging
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.modeling.forecast import generate_forecasts
from src.modeling.registry import load_latest
from src.utils import load_parquet, parse_dev_flag, setup_logging

logger = logging.getLogger(__name__)


def main():
    dev = parse_dev_flag()
    setup_logging("04_forecast")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("FORECASTING — %s mode", "DEV" if dev else "FULL")
    logger.info("=" * 60)

    # Load panel
    suffix = "_dev" if dev else ""
    panel_path = config.get_path("panels") / f"panel{suffix}.parquet"
    panel = load_parquet(panel_path, coerce_numeric=True)

    if panel is None:
        logger.error("Panel not found. Run 02_process_data.py first.")
        sys.exit(1)

    # Load model
    result = load_latest(config)
    if result is None:
        logger.error("No trained model found. Run 03_train_model.py first.")
        sys.exit(1)

    model, metadata = result

    # Generate forecasts
    forecasts = generate_forecasts(panel, model, config)

    logger.info("Forecasting complete. %d countries forecasted.", len(forecasts))


if __name__ == "__main__":
    main()

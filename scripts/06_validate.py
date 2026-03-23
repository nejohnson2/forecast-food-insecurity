"""Script 06: Run validation against annual benchmarks and diagnostics.

Usage:
    python scripts/06_validate.py          # Full run
    python scripts/06_validate.py --dev     # Dev run
"""

import logging
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.modeling.registry import load_latest
from src.validation.annual_validation import validate_against_annual
from src.validation.diagnostics import run_diagnostics
from src.utils import load_parquet, parse_dev_flag, setup_logging

logger = logging.getLogger(__name__)


def main():
    dev = parse_dev_flag()
    setup_logging("06_validate")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("VALIDATION — %s mode", "DEV" if dev else "FULL")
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

    # Annual validation
    logger.info("--- Annual Validation ---")
    annual_results = validate_against_annual(panel, model, config)

    # Diagnostics
    logger.info("--- Model Diagnostics ---")
    diagnostics = run_diagnostics(panel, model, config)

    logger.info("Validation complete.")


if __name__ == "__main__":
    main()

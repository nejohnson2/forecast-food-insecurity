"""Script 02: Process raw data into analysis-ready panel.

Usage:
    python scripts/02_process_data.py          # Full run
    python scripts/02_process_data.py --dev     # Dev run
"""

import logging
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.processing.panel import build_panel, save_panel
from src.utils import parse_dev_flag, setup_logging

logger = logging.getLogger(__name__)


def main():
    dev = parse_dev_flag()
    setup_logging("02_process_data")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("DATA PROCESSING — %s mode", "DEV" if dev else "FULL")
    logger.info("=" * 60)

    panel = build_panel(config)
    path = save_panel(panel, config)

    logger.info("Panel saved to: %s", path)
    logger.info("Done.")


if __name__ == "__main__":
    main()

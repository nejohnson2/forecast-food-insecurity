"""Script 01: Collect all raw data from external sources.

Usage:
    python scripts/01_collect_data.py          # Full run (20 countries)
    python scripts/01_collect_data.py --dev     # Dev run (3 countries, recent data)
"""

import logging
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.data.acled import ACLEDCollector
from src.data.commodities import CommodityCollector
from src.data.fao import FAOCollector
from src.data.imf import IMFCollector
from src.data.ipc import IPCCollector
from src.data.nasa_power import NASAPowerCollector
from src.data.ndvi import NDVICollector
from src.data.worldbank import WorldBankCollector
from src.utils import parse_dev_flag, setup_logging

logger = logging.getLogger(__name__)

COLLECTORS = [
    ("IPC (target variable)", IPCCollector),
    ("World Bank (WDI)", WorldBankCollector),
    ("Commodity prices", CommodityCollector),
    ("NASA POWER (climate)", NASAPowerCollector),
    ("FAO (food prices, PoU)", FAOCollector),
    ("ACLED (conflict)", ACLEDCollector),
    ("NDVI (vegetation)", NDVICollector),
    ("IMF WEO (macro forecasts)", IMFCollector),
]


def main():
    dev = parse_dev_flag()
    setup_logging("01_collect_data")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("DATA COLLECTION — %s mode", "DEV" if dev else "FULL")
    logger.info("Countries: %s", ", ".join(config.country_list))
    logger.info("Date range: %s to %s", config.date_start, config.date_end)
    logger.info("=" * 60)

    results = {}
    for name, collector_cls in COLLECTORS:
        logger.info("--- Collecting: %s ---", name)
        try:
            collector = collector_cls(config)
            df = collector.collect()
            if df is not None and not df.empty:
                results[name] = len(df)
                logger.info("[OK] %s: %d rows", name, len(df))
            else:
                results[name] = 0
                logger.warning("[WARN] %s: no data collected", name)
        except Exception:
            results[name] = -1
            logger.exception("[ERROR] %s: collection failed", name)

    # Summary
    logger.info("=" * 60)
    logger.info("COLLECTION SUMMARY")
    for name, count in results.items():
        status = "OK" if count > 0 else ("FAILED" if count < 0 else "EMPTY")
        logger.info("  %-30s %s (%s rows)", name, status, count)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

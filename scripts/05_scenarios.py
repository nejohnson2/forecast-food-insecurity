"""Script 05: Run scenario analysis (SHAP counterfactual + SRP simulation).

Usage:
    python scripts/05_scenarios.py          # Full run (1000 scenarios)
    python scripts/05_scenarios.py --dev     # Dev run (100 scenarios)
"""

import logging
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.modeling.importance import compute_importance
from src.modeling.registry import load_latest
from src.modeling.train import get_feature_columns
from src.scenarios.risk_profiles import compute_risk_profiles
from src.scenarios.shap_counterfactual import run_counterfactual_analysis
from src.scenarios.srp_simulation import run_srp_simulation
from src.utils import load_parquet, parse_dev_flag, setup_logging

logger = logging.getLogger(__name__)


def main():
    dev = parse_dev_flag()
    setup_logging("05_scenarios")
    config = load_config(dev=dev)

    logger.info("=" * 60)
    logger.info("SCENARIO ANALYSIS — %s mode (%d scenarios)",
                "DEV" if dev else "FULL", config.n_scenarios)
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

    # --- SHAP Counterfactual Analysis ---
    logger.info("--- SHAP Counterfactual Analysis ---")
    importance = compute_importance(panel, model, config)
    counterfactual_results = run_counterfactual_analysis(
        panel, model, config, explainer=importance["explainer"]
    )

    # --- SRP Simulation ---
    logger.info("--- SRP Stochastic Risk Profiling ---")
    srp_results = run_srp_simulation(panel, model, config)

    # --- Risk Profiles ---
    if not srp_results.empty:
        logger.info("--- Computing Risk Profiles ---")
        risk_profiles = compute_risk_profiles(srp_results, config)

    logger.info("Scenario analysis complete.")


if __name__ == "__main__":
    main()

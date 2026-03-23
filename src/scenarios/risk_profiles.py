"""Risk profile generation from SRP scenario results.

Aggregates scenario predictions into probabilistic risk summaries per country.
"""

import logging

import numpy as np
import pandas as pd

from src.config import Config
from src.utils import save_parquet

logger = logging.getLogger(__name__)


def compute_risk_profiles(
    scenario_results: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    """Compute probabilistic risk profiles from SRP simulation results.

    For each country:
    - Distribution statistics (mean, median, percentiles)
    - Exceedance probabilities at configured thresholds
    - Value-at-Risk and Expected Shortfall analogs

    Returns:
        DataFrame with one row per country.
    """
    thresholds = config.model_cfg.get("scenarios", {}).get(
        "srp", {}
    ).get("exceedance_thresholds", [0.05, 0.10, 0.15, 0.20, 0.30])

    profiles = []

    for iso3, group in scenario_results.groupby("iso3"):
        preds = group["scenario_pred"].values
        deltas = group["delta"].values
        baseline = group["baseline_pred"].iloc[0]

        profile = {
            "iso3": iso3,
            "baseline_pred": float(baseline),
            "n_scenarios": len(preds),
            # Distribution statistics
            "mean_pred": float(np.mean(preds)),
            "median_pred": float(np.median(preds)),
            "std_pred": float(np.std(preds)),
            "p5": float(np.percentile(preds, 5)),
            "p25": float(np.percentile(preds, 25)),
            "p75": float(np.percentile(preds, 75)),
            "p95": float(np.percentile(preds, 95)),
            "iqr": float(np.percentile(preds, 75) - np.percentile(preds, 25)),
            # Delta statistics
            "mean_delta": float(np.mean(deltas)),
            "max_delta": float(np.max(deltas)),
            "min_delta": float(np.min(deltas)),
        }

        # Exceedance probabilities
        for threshold in thresholds:
            p_exceed = float(np.mean(preds > threshold))
            profile[f"p_exceed_{int(threshold * 100)}pct"] = p_exceed

        # Value-at-Risk analog (95th percentile of predictions)
        profile["var_95"] = float(np.percentile(preds, 95))

        # Expected Shortfall (mean of worst 5% outcomes)
        cutoff = np.percentile(preds, 95)
        tail = preds[preds >= cutoff]
        profile["expected_shortfall_95"] = float(np.mean(tail)) if len(tail) > 0 else float(cutoff)

        # Vulnerability score: composite of tail risk
        # Higher = more vulnerable to shocks
        profile["vulnerability_score"] = float(
            0.4 * profile["expected_shortfall_95"] +
            0.3 * profile["std_pred"] +
            0.3 * profile["max_delta"]
        )

        profiles.append(profile)

    result = pd.DataFrame(profiles)
    result = result.sort_values("vulnerability_score", ascending=False)

    # Save
    out_dir = config.get_path("scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(result, out_dir / "risk_profiles.parquet")
    result.to_csv(out_dir / "risk_profiles.csv", index=False)

    # Log summary
    logger.info("Risk profiles computed for %d countries", len(result))
    logger.info("Top 5 most vulnerable countries:")
    for _, row in result.head(5).iterrows():
        logger.info(
            "  %s: mean=%.1f%%, p95=%.1f%%, ES95=%.1f%%, vulnerability=%.3f",
            row["iso3"],
            row["mean_pred"] * 100,
            row["p95"] * 100,
            row["expected_shortfall_95"] * 100,
            row["vulnerability_score"],
        )

    return result

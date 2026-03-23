"""Merge all data sources into a unified country-month panel."""

import logging
from pathlib import Path

import pandas as pd

from src.config import Config
from src.utils import make_country_month_skeleton

logger = logging.getLogger(__name__)


def load_source(path: Path, name: str) -> pd.DataFrame | None:
    """Load a cached data source."""
    files = list(path.glob(f"{name}*.parquet"))
    if not files:
        logger.warning("No cached data found for %s in %s", name, path)
        return None
    # Use the most recent file
    f = sorted(files)[-1]
    df = pd.read_parquet(f)
    logger.info("Loaded %s: %d rows", name, len(df))
    return df


def merge_panel(config: Config) -> pd.DataFrame:
    """Build the master country-month panel by merging all data sources.

    Creates a skeleton of all countries x months, then left-joins each source.
    """
    # Create skeleton
    skeleton = make_country_month_skeleton(
        config.country_list, config.date_start, config.date_end
    )
    logger.info("Panel skeleton: %d rows (%d countries x months)",
                len(skeleton), len(config.country_list))

    raw_dir = config.get_path("raw")

    # Load each source and merge
    # 1. IPC (target variable)
    ipc = load_source(raw_dir / "ipc", "ipc")
    if ipc is not None:
        ipc_cols = [c for c in ipc.columns if c.startswith("ipc_") or c == "pop_analyzed"]
        skeleton = skeleton.merge(
            ipc[["iso3", "year_month"] + ipc_cols],
            on=["iso3", "year_month"], how="left"
        )

    # 2. World Bank (annual → forward-fill within country)
    wb = load_source(raw_dir / "worldbank", "worldbank")
    if wb is not None:
        wb_features = [c for c in wb.columns if c not in ["iso3", "year_month", "year"]]
        wb_monthly = _expand_annual_to_monthly(wb, skeleton, wb_features)
        skeleton = skeleton.merge(wb_monthly, on=["iso3", "year_month"], how="left")

    # 3. Commodity prices (global → broadcast to all countries)
    commodities = load_source(raw_dir / "commodities", "commodities")
    if commodities is not None:
        comm_cols = [c for c in commodities.columns
                     if c not in ["iso3", "year_month"]]
        comm = commodities[["year_month"] + comm_cols].copy()
        skeleton = skeleton.merge(comm, on="year_month", how="left")

    # 4. NASA POWER (monthly, country-specific)
    nasa = load_source(raw_dir / "nasa_power", "nasa_power")
    if nasa is not None:
        nasa_cols = [c for c in nasa.columns if c not in ["iso3", "year_month"]]
        skeleton = skeleton.merge(
            nasa[["iso3", "year_month"] + nasa_cols],
            on=["iso3", "year_month"], how="left"
        )

    # 5. FAO (mixed frequency)
    fao = load_source(raw_dir / "fao", "fao")
    if fao is not None:
        # pou_pct is annual (validation only), food_price_index may be monthly
        fao_cols = [c for c in fao.columns if c not in ["iso3", "year_month"]]
        skeleton = skeleton.merge(
            fao[["iso3", "year_month"] + fao_cols],
            on=["iso3", "year_month"], how="left"
        )
        # Forward-fill annual FAO values within country
        annual_fao = [c for c in ["pou_pct"] if c in skeleton.columns]
        if annual_fao:
            skeleton = _ffill_within_country(skeleton, annual_fao)

    # 6. ACLED (monthly, country-specific)
    acled = load_source(raw_dir / "acled", "acled")
    if acled is not None:
        acled_cols = [c for c in acled.columns if c not in ["iso3", "year_month"]]
        skeleton = skeleton.merge(
            acled[["iso3", "year_month"] + acled_cols],
            on=["iso3", "year_month"], how="left"
        )
        # Fill missing conflict months with 0 (no events = 0, not missing)
        for col in ["conflict_events", "conflict_fatalities", "battles",
                     "violence_against_civilians"]:
            if col in skeleton.columns:
                skeleton[col] = skeleton[col].fillna(0)

    # 7. NDVI (monthly, country-specific)
    ndvi = load_source(raw_dir / "ndvi", "ndvi")
    if ndvi is not None:
        ndvi_cols = [c for c in ndvi.columns if c not in ["iso3", "year_month"]]
        skeleton = skeleton.merge(
            ndvi[["iso3", "year_month"] + ndvi_cols],
            on=["iso3", "year_month"], how="left"
        )

    # 8. IMF WEO (annual → forward-fill)
    imf = load_source(raw_dir / "imf", "imf")
    if imf is not None:
        imf_cols = [c for c in imf.columns if c not in ["iso3", "year_month"]]
        imf_monthly = _expand_annual_to_monthly(imf, skeleton, imf_cols)
        skeleton = skeleton.merge(imf_monthly, on=["iso3", "year_month"], how="left")

    # Sort
    skeleton = skeleton.sort_values(["iso3", "year_month"]).reset_index(drop=True)

    logger.info("Merged panel: %d rows, %d columns", len(skeleton), len(skeleton.columns))
    logger.info("Columns: %s", list(skeleton.columns))

    return skeleton


def _expand_annual_to_monthly(
    annual_df: pd.DataFrame,
    skeleton: pd.DataFrame,
    value_cols: list[str],
) -> pd.DataFrame:
    """Expand annual data to monthly by forward-filling within each country.

    Annual values are assigned to their year_month (typically YYYY-07),
    then forward-filled to cover all months until the next annual observation.
    This avoids look-ahead bias.
    """
    # Merge annual data onto skeleton
    keep_cols = ["iso3", "year_month"] + [c for c in value_cols if c in annual_df.columns]
    merged = skeleton[["iso3", "year_month"]].merge(
        annual_df[keep_cols], on=["iso3", "year_month"], how="left"
    )

    # Forward-fill within country
    merged = _ffill_within_country(merged, [c for c in value_cols if c in merged.columns])
    return merged


def _ffill_within_country(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Forward-fill specified columns within each country group."""
    df = df.sort_values(["iso3", "year_month"])
    for col in cols:
        if col in df.columns:
            df[col] = df.groupby("iso3")[col].ffill()
    return df

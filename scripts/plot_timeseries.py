"""Generate time series visualizations for all available data sources.

Outputs to outputs/figures/timeseries/
"""

import sys

sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

from src.constants import COUNTRIES

OUT_DIR = Path("outputs/figures/timeseries")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Style
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

PALETTE = sns.color_palette("tab20", 20)
COUNTRY_COLORS = {iso3: PALETTE[i] for i, iso3 in enumerate(sorted(COUNTRIES.keys()))}


def to_dt(df, col="year_month"):
    """Convert year_month string to datetime for plotting."""
    df = df.copy()
    df[col] = df[col].astype(str).str[:7]
    df["date"] = pd.to_datetime(df[col] + "-01", format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["date"])
    return df


def save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {name}.png")


# ══════════════════════════════════════════════════════════
# 1. IPC Phase 3+ Share by Country
# ══════════════════════════════════════════════════════════
print("1. IPC Phase 3+ time series")
ipc = to_dt(pd.read_parquet("data/raw/ipc/ipc.parquet"))

fig, ax = plt.subplots(figsize=(14, 7))
for iso3, grp in ipc.sort_values("date").groupby("iso3"):
    ax.plot(grp["date"], grp["ipc_phase3plus_share"] * 100,
            "o-", label=COUNTRIES.get(iso3, iso3), color=COUNTRY_COLORS[iso3],
            markersize=5, linewidth=1.5)
ax.set_ylabel("Population in IPC Phase 3+ (%)")
ax.set_xlabel("")
ax.set_title("IPC Phase 3+ Population Share by Country (2017-2023)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
save(fig, "01_ipc_phase3plus_by_country")

# Stacked area for a few key countries
print("   IPC stacked phases")
for iso3 in ["ETH", "KEN", "MOZ", "MDG"]:
    cdata = ipc[ipc["iso3"] == iso3].sort_values("date")
    if len(cdata) < 3:
        continue
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(cdata["date"],
                 cdata["ipc_phase1_share"] * 100,
                 cdata["ipc_phase2_share"] * 100,
                 cdata["ipc_phase3plus_share"] * 100,
                 labels=["Phase 1 (Minimal)", "Phase 2 (Stressed)", "Phase 3+ (Crisis+)"],
                 colors=["#2ecc71", "#f39c12", "#e74c3c"], alpha=0.8)
    ax.set_ylabel("Population Share (%)")
    ax.set_title(f"IPC Phase Distribution: {COUNTRIES[iso3]}")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    save(fig, f"01_ipc_phases_{iso3}")


# ══════════════════════════════════════════════════════════
# 2. Global Commodity Prices (combined figure)
# ══════════════════════════════════════════════════════════
print("2. Commodity prices")
comm = to_dt(pd.read_parquet("data/raw/commodities/commodities.parquet"))

fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

# Panel A: Price indices
ax = axes[0]
for col, label, color in [
    ("food_price_index_global", "Food", "#e74c3c"),
    ("energy_price_index", "Energy", "#3498db"),
    ("grains_price_index", "Grains", "#f39c12"),
    ("fertilizer_price_index", "Fertilizer", "#2ecc71"),
]:
    if col in comm.columns:
        ax.plot(comm["date"], comm[col], label=label, color=color, linewidth=1.5)
ax.set_ylabel("Index (2010 = 100)")
ax.set_title("World Bank Commodity Price Indices (Monthly)")
ax.legend(ncol=4, loc="upper right")

# Panel B: Crude oil price
ax = axes[1]
ax.fill_between(comm["date"], 0, comm["crude_oil_price"], alpha=0.3, color="#3498db")
ax.plot(comm["date"], comm["crude_oil_price"], color="#3498db", linewidth=1.5)
ax.set_ylabel("Price ($/barrel)")
ax.set_title("Crude Oil Price (Brent Average)")
ax.set_xlabel("")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator(2))

plt.tight_layout()
save(fig, "02_commodity_prices")


# ══════════════════════════════════════════════════════════
# 3. Climate Variables (NASA POWER) — multi-panel per country
# ══════════════════════════════════════════════════════════
print("3. Climate variables")
nasa = to_dt(pd.read_parquet("data/raw/nasa_power/nasa_power.parquet"))

# 3a. Temperature by country (small multiples)
fig, axes = plt.subplots(5, 4, figsize=(20, 18), sharex=True)
axes = axes.flatten()
for i, iso3 in enumerate(sorted(COUNTRIES.keys())):
    ax = axes[i]
    cdata = nasa[nasa["iso3"] == iso3].sort_values("date")
    if cdata.empty:
        ax.set_title(iso3)
        continue
    ax.plot(cdata["date"], cdata["temp_mean"], color="#e74c3c", linewidth=0.8, alpha=0.8)
    ax.fill_between(cdata["date"], cdata["temp_mean"], cdata["temp_max"],
                    alpha=0.2, color="#e74c3c")
    ax.set_title(COUNTRIES[iso3], fontsize=10, fontweight="bold")
    ax.set_ylabel("Temp (C)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.suptitle("Monthly Temperature (Mean and Max) by Country", fontsize=14, y=1.01)
plt.tight_layout()
save(fig, "03a_temperature_by_country")

# 3b. Precipitation by country
fig, axes = plt.subplots(5, 4, figsize=(20, 18), sharex=True)
axes = axes.flatten()
for i, iso3 in enumerate(sorted(COUNTRIES.keys())):
    ax = axes[i]
    cdata = nasa[nasa["iso3"] == iso3].sort_values("date")
    if cdata.empty:
        ax.set_title(iso3)
        continue
    ax.bar(cdata["date"], cdata["precipitation"], width=25, color="#3498db", alpha=0.7)
    ax.set_title(COUNTRIES[iso3], fontsize=10, fontweight="bold")
    ax.set_ylabel("mm/day", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.suptitle("Monthly Precipitation by Country", fontsize=14, y=1.01)
plt.tight_layout()
save(fig, "03b_precipitation_by_country")

# 3c. Soil moisture by country
fig, axes = plt.subplots(5, 4, figsize=(20, 18), sharex=True)
axes = axes.flatten()
for i, iso3 in enumerate(sorted(COUNTRIES.keys())):
    ax = axes[i]
    cdata = nasa[nasa["iso3"] == iso3].sort_values("date")
    if cdata.empty:
        ax.set_title(iso3)
        continue
    ax.plot(cdata["date"], cdata["soil_moisture"], color="#27ae60", linewidth=0.8)
    ax.set_title(COUNTRIES[iso3], fontsize=10, fontweight="bold")
    ax.set_ylabel("Fraction", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.suptitle("Root-Zone Soil Moisture by Country", fontsize=14, y=1.01)
plt.tight_layout()
save(fig, "03c_soil_moisture_by_country")


# ══════════════════════════════════════════════════════════
# 4. FAO Food Price Index by Country
# ══════════════════════════════════════════════════════════
print("4. FAO food prices")
fao = to_dt(pd.read_parquet("data/raw/fao/fao.parquet"))

# Food CPI
fao_cpi = fao[fao["food_price_index"].notna()].copy()
fig, ax = plt.subplots(figsize=(14, 7))
for iso3, grp in fao_cpi.sort_values("date").groupby("iso3"):
    ax.plot(grp["date"], grp["food_price_index"], label=COUNTRIES.get(iso3, iso3),
            color=COUNTRY_COLORS[iso3], linewidth=1, alpha=0.8)
ax.set_ylabel("Consumer Food Price Index")
ax.set_title("FAO Consumer Food Price Index by Country (Monthly)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator(2))
save(fig, "04a_fao_food_cpi_by_country")

# PoU (annual)
fao_pou = fao[fao["pou_pct"].notna()].copy()
if not fao_pou.empty:
    fig, ax = plt.subplots(figsize=(14, 7))
    for iso3, grp in fao_pou.sort_values("date").groupby("iso3"):
        ax.plot(grp["date"], grp["pou_pct"], "o-", label=COUNTRIES.get(iso3, iso3),
                color=COUNTRY_COLORS[iso3], markersize=4, linewidth=1.5)
    ax.set_ylabel("Prevalence of Undernourishment (%)")
    ax.set_title("FAO Prevalence of Undernourishment by Country (Annual)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    save(fig, "04b_fao_pou_by_country")


# ══════════════════════════════════════════════════════════
# 5. World Bank Macro Indicators
# ══════════════════════════════════════════════════════════
print("5. World Bank macro indicators")
wb = to_dt(pd.read_parquet("data/raw/worldbank/worldbank.parquet"))

macro_vars = [
    ("gdp_growth", "GDP Growth (%)", "#3498db"),
    ("inflation_cpi", "Inflation, CPI (%)", "#e74c3c"),
    ("exchange_rate", "Exchange Rate (LCU/$)", "#f39c12"),
    ("trade_pct_gdp", "Trade (% of GDP)", "#2ecc71"),
]

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for ax, (col, title, color) in zip(axes.flatten(), macro_vars):
    sub = wb[wb[col].notna()]
    for iso3, grp in sub.sort_values("date").groupby("iso3"):
        ax.plot(grp["date"], grp[col], "o-", color=COUNTRY_COLORS[iso3],
                markersize=3, linewidth=1, alpha=0.6)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
plt.suptitle("World Bank Macroeconomic Indicators (Annual, 20 Countries)", fontsize=14)
plt.tight_layout()
save(fig, "05a_wb_macro_indicators")

# Governance
gov_vars = [
    ("political_stability", "Political Stability"),
    ("corruption_control", "Control of Corruption"),
]
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, (col, title) in zip(axes, gov_vars):
    sub = wb[wb[col].notna()]
    for iso3, grp in sub.sort_values("date").groupby("iso3"):
        ax.plot(grp["date"], grp[col], "o-", color=COUNTRY_COLORS[iso3],
                markersize=3, linewidth=1, alpha=0.6)
    ax.set_title(title)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
plt.suptitle("World Governance Indicators (Annual, 20 Countries)", fontsize=14)
plt.tight_layout()
save(fig, "05b_wb_governance")

# Health
health_vars = [
    ("stunting_pct", "Stunting Prevalence (%)"),
    ("wasting_pct", "Wasting Prevalence (%)"),
    ("water_access_pct", "Basic Water Access (%)"),
]
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (col, title) in zip(axes, health_vars):
    sub = wb[wb[col].notna()]
    for iso3, grp in sub.sort_values("date").groupby("iso3"):
        ax.plot(grp["date"], grp[col], "o-", color=COUNTRY_COLORS[iso3],
                markersize=3, linewidth=1, alpha=0.6)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
plt.suptitle("Health & Nutrition Indicators (Annual, 20 Countries)", fontsize=14)
plt.tight_layout()
save(fig, "05c_wb_health")

# Poverty
fig, ax = plt.subplots(figsize=(14, 7))
pov = wb[wb["poverty_headcount"].notna()]
for iso3, grp in pov.sort_values("date").groupby("iso3"):
    ax.plot(grp["date"], grp["poverty_headcount"], "o-",
            label=COUNTRIES.get(iso3, iso3), color=COUNTRY_COLORS[iso3],
            markersize=4, linewidth=1.5)
ax.set_ylabel("Population below $2.15/day (%)")
ax.set_title("Poverty Headcount Ratio by Country (Annual)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "05d_wb_poverty")


# ══════════════════════════════════════════════════════════
# 6. IMF Forecasts
# ══════════════════════════════════════════════════════════
print("6. IMF WEO forecasts")
imf = to_dt(pd.read_parquet("data/raw/imf/imf.parquet"))

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
imf_vars = [
    ("imf_gdp_growth_forecast", "GDP Growth Forecast (%)"),
    ("imf_inflation_forecast", "Inflation Forecast (%)"),
    ("imf_current_account_pct_gdp", "Current Account (% GDP)"),
]
for ax, (col, title) in zip(axes, imf_vars):
    sub = imf[imf[col].notna()]
    for iso3, grp in sub.sort_values("date").groupby("iso3"):
        ax.plot(grp["date"], grp[col], "o-", color=COUNTRY_COLORS[iso3],
                markersize=3, linewidth=1, alpha=0.6)
    ax.set_title(title)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
plt.suptitle("IMF World Economic Outlook Forecasts (Annual, 20 Countries)", fontsize=14)
plt.tight_layout()
save(fig, "06_imf_weo_forecasts")


# ══════════════════════════════════════════════════════════
# 7. Combined overview: IPC + key drivers for selected countries
# ══════════════════════════════════════════════════════════
print("7. Combined panels for key countries")
panel = pd.read_parquet("data/panels/panel.parquet")
# Coerce numeric
for col in panel.columns:
    if col not in ["iso3", "year_month", "split"]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")
panel = to_dt(panel)

ipc_col = "ipc_phase3plus_share" if "ipc_phase3plus_share" in panel.columns else "target"
for iso3 in ["ETH", "KEN", "MOZ", "MDG", "MWI", "UGA"]:
    cdata = panel[panel["iso3"] == iso3].sort_values("date")
    if cdata[ipc_col].notna().sum() < 2:
        continue

    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)

    # Panel A: IPC Phase 3+
    ax = axes[0]
    mask = cdata[ipc_col].notna()
    ax.plot(cdata.loc[mask, "date"], cdata.loc[mask, ipc_col] * 100,
            "o-", color="#e74c3c", markersize=5, linewidth=2)
    ax.set_ylabel("IPC Phase 3+ (%)")
    ax.set_title(f"{COUNTRIES[iso3]}: Food Insecurity and Key Drivers", fontsize=13, fontweight="bold")

    # Panel B: Temperature
    ax = axes[1]
    ax.plot(cdata["date"], cdata["temp_mean"], color="#e74c3c", linewidth=0.8)
    ax.set_ylabel("Temp Mean (C)")

    # Panel C: Precipitation
    ax = axes[2]
    ax.bar(cdata["date"], cdata["precipitation"], width=25, color="#3498db", alpha=0.6)
    ax.set_ylabel("Precip (mm/day)")

    # Panel D: Food price
    ax = axes[3]
    ax.plot(cdata["date"], cdata["food_price_index"], color="#f39c12", linewidth=1)
    ax.set_ylabel("Food Price Index")

    # Panel E: Global oil + food indices
    ax = axes[4]
    ax.plot(cdata["date"], cdata["crude_oil_price"], label="Oil ($/bbl)",
            color="#3498db", linewidth=1)
    ax2 = ax.twinx()
    ax2.plot(cdata["date"], cdata["food_price_index_global"], label="Global Food Index",
             color="#e74c3c", linewidth=1, linestyle="--")
    ax.set_ylabel("Oil Price ($/bbl)")
    ax2.set_ylabel("Food Index")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))

    plt.tight_layout()
    save(fig, f"07_combined_{iso3}")


# ══════════════════════════════════════════════════════════
# 8. Cross-country comparison: climate anomalies heatmap
# ══════════════════════════════════════════════════════════
print("8. Climate anomaly heatmaps")
nasa_full = to_dt(pd.read_parquet("data/raw/nasa_power/nasa_power.parquet"))

for var, label, cmap in [
    ("temp_mean", "Temperature (C)", "RdBu_r"),
    ("precipitation", "Precipitation (mm/day)", "BrBG"),
    ("soil_moisture", "Soil Moisture", "BrBG"),
]:
    # Compute anomaly as deviation from country mean
    pivot = nasa_full.pivot_table(index="iso3", columns="year_month", values=var)
    country_means = pivot.mean(axis=1)
    anomaly = pivot.sub(country_means, axis=0)

    # Subsample columns for readability (every 6 months)
    cols = sorted(anomaly.columns)
    cols_sub = cols[::6]
    anomaly_sub = anomaly[cols_sub]

    fig, ax = plt.subplots(figsize=(20, 8))
    vmax = anomaly_sub.abs().quantile(0.95).max()
    sns.heatmap(anomaly_sub, cmap=cmap, center=0, vmin=-vmax, vmax=vmax,
                ax=ax, cbar_kws={"label": f"{label} Anomaly"}, xticklabels=True)
    ax.set_title(f"{label} Anomaly by Country (Semi-Annual)", fontsize=13)
    ax.set_ylabel("")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=9)
    save(fig, f"08_anomaly_heatmap_{var}")


print(f"\nDone! {len(list(OUT_DIR.glob('*.png')))} figures saved to {OUT_DIR}")

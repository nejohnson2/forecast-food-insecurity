"""Constants for the food insecurity forecasting project."""

# Feed the Future target countries (20)
COUNTRIES = {
    "BGD": "Bangladesh",
    "COD": "Democratic Republic of the Congo",
    "ETH": "Ethiopia",
    "GHA": "Ghana",
    "GTM": "Guatemala",
    "HND": "Honduras",
    "KEN": "Kenya",
    "LBR": "Liberia",
    "MDG": "Madagascar",
    "MWI": "Malawi",
    "MLI": "Mali",
    "MOZ": "Mozambique",
    "NPL": "Nepal",
    "NER": "Niger",
    "NGA": "Nigeria",
    "RWA": "Rwanda",
    "SEN": "Senegal",
    "TZA": "Tanzania",
    "UGA": "Uganda",
    "ZMB": "Zambia",
}

DEV_COUNTRIES = ["ETH", "KEN", "NGA"]

ALL_ISO3 = sorted(COUNTRIES.keys())

# Seeds for reproducibility
MASTER_SEED = 42
SEEDS = {
    "xgboost": 42,
    "optuna": 43,
    "scenario_sampling": 44,
    "bootstrap": 45,
}

# Date range
DATE_START = "2010-01"
DATE_END = "2025-12"
DEV_DATE_START = "2022-01"

# IPC phase thresholds
IPC_CRISIS_PHASES = [3, 4, 5]  # Phase 3+ = crisis or worse

# Forecast horizon
FORECAST_HORIZON_MONTHS = 6

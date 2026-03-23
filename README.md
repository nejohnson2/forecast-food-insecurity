# Food Insecurity Forecasting Model

Country-level food insecurity forecasting for the 20 Feed the Future countries, predicting IPC Phase 3+ population share 6 months ahead using XGBoost.

## Research Objectives

1. **Predict** prevalence of food insecurity (IPC Phase 3+ share) and validate against prevalence of undernourishment (FAO PoU) and poverty headcount (World Bank)
2. **Identify** the most important drivers of food insecurity across price, climate, conflict, and macroeconomic dimensions
3. **Assess risk** through two scenario analysis approaches:
   - SHAP-based counterfactual perturbation (e.g., "what if oil prices spike 30%?")
   - SRP-style stochastic risk profiling with correlated shock simulation (1000+ scenarios per country)

## Target Countries (20 Feed the Future)

Bangladesh, DRC, Ethiopia, Ghana, Guatemala, Honduras, Kenya, Liberia, Madagascar, Malawi, Mali, Mozambique, Nepal, Niger, Nigeria, Rwanda, Senegal, Tanzania, Uganda, Zambia

## Data Sources

| Source | Variables | Frequency | API/Access |
|--------|-----------|-----------|------------|
| IPC API / HDX | Phase classifications (target) | Irregular | IPC API |
| World Bank WDI | GDP, inflation, exchange rate, poverty, health, governance | Annual | `wbgapi` |
| World Bank Pink Sheet | Oil, food, grains, fertilizer prices | Monthly | Excel download |
| NASA POWER | Temperature, precipitation, soil moisture, solar radiation | Monthly | REST API |
| FAOSTAT | Food CPI, Prevalence of Undernourishment | Monthly/Annual | REST API |
| ACLED | Conflict events, fatalities by type | Daily→Monthly | REST API (key required) |
| MODIS/FEWS NET | NDVI vegetation health | Monthly | USGS/HDX |
| IMF WEO | GDP growth, inflation, current account forecasts | Semi-annual | REST API |

## Setup

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Or use Make
make setup
```

### API Keys

Create a `.env` file in the project root:

```
ACLED_API_KEY=your_key_here
ACLED_EMAIL=your_email_here
```

- ACLED: Register at https://developer.acleddata.com/
- Other APIs (World Bank, NASA POWER, FAO, IMF) do not require keys

## Usage

### Full Pipeline

```bash
# Run entire pipeline (20 countries, 2010-2025)
make all

# Or run individual stages
make collect    # Download all data
make process    # Clean, merge, feature engineer
make train      # Train XGBoost with temporal CV
make forecast   # Generate 6-month forecasts
make scenarios  # Run SHAP + SRP scenario analysis
make validate   # Validate against annual benchmarks
make visualize  # Generate all figures
```

### Development Mode

```bash
# Fast iteration: 3 countries (ETH, KEN, NGA), recent data, fewer estimators
make dev
```

### Individual Scripts

```bash
source .venv/bin/activate

python scripts/01_collect_data.py --dev    # Collect data (dev mode)
python scripts/02_process_data.py --dev    # Process into panel
python scripts/03_train_model.py --dev     # Train model
python scripts/04_forecast.py --dev        # Generate forecasts
python scripts/05_scenarios.py --dev       # Scenario analysis
python scripts/06_validate.py --dev        # Validation
python scripts/07_visualize.py --dev       # Generate plots
```

## Project Structure

```
forecast-food-security/
├── config/                 # YAML configuration (countries, features, model, paths)
├── src/
│   ├── data/               # Data collectors (one per source)
│   ├── processing/         # Clean, merge, feature engineering, panel assembly
│   ├── modeling/           # XGBoost training, evaluation, forecasting
│   ├── scenarios/          # SHAP counterfactual + SRP simulation
│   ├── validation/         # Temporal CV, annual validation, diagnostics
│   └── visualization/      # All plots (reads saved results, no recomputation)
├── scripts/                # Pipeline orchestration scripts (01-07)
├── data/                   # Raw and processed data (gitignored)
├── outputs/                # Models, predictions, scenarios, figures (gitignored)
├── notebooks/              # EDA only
└── tests/
```

## Methodology

### Model
- **Pooled XGBoost** across all 20 countries (shared learning, country features for heterogeneity)
- **Target**: IPC Phase 3+ population share (continuous [0,1])
- **Forecast horizon**: 6 months (features at time t predict target at t+6)

### Features
- **Lags**: 1, 3, 6, 12 months for all numeric features
- **Rolling statistics**: 3, 6, 12 month rolling mean and std
- **Anomalies**: Z-score relative to same calendar month (seasonal anomaly)
- **Rate of change**: Year-over-year percent change
- **Calendar**: Cyclical month encoding (sin/cos)
- **Country**: Categorical country code
- Missing values handled natively by XGBoost (no imputation)

### Validation
- **Temporal cross-validation**: Expanding window, 3-month steps, 6-month forecast horizon
- **Annual validation**: Spearman rank correlation with FAO PoU and World Bank poverty
- **Diagnostics**: Residual analysis, country-level bias, feature group ablation

### Scenario Analysis
1. **SHAP Counterfactual**: Perturb features (oil +30%, drought, conflict surge, etc.) and measure predicted impact per country
2. **SRP Simulation**: Fit Gaussian copula to historical feature distributions, sample 1000+ correlated scenarios, generate probabilistic risk profiles with exceedance probabilities and vulnerability rankings

## Configuration

All configuration is in `config/`:
- `countries.yaml` — country list, centroids, bounding boxes
- `features.yaml` — indicator codes, feature groups, lag/window settings
- `model.yaml` — XGBoost hyperparameters, CV settings, scenario parameters
- `paths.yaml` — data and output paths

## Reproducibility

- All random seeds are pinned in `config/model.yaml` and `src/constants.py`
- Experiment tracking via CSV log at `outputs/experiments.csv`
- Model registry saves model + metadata JSON per training run
- Dependencies pinned in `requirements.txt`

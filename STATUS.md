# Project Status — 2026-03-20

## Current State: Code Complete, Ready for Data Collection

The full pipeline is implemented and all module imports verified. No data has been collected yet.

## Completed

- **Project scaffolding**: Directory structure, config YAMLs, Makefile, .gitignore, requirements.txt
- **Core infrastructure**: Config loader, constants, utilities, logging setup
- **Data collectors** (8 sources): IPC, World Bank, FAO, ACLED, NASA POWER, NDVI, IMF, commodity prices
- **Processing pipeline**: Cleaning, merging (country-month panel), feature engineering (lags, rolling stats, anomalies, seasonal encoding), annual-to-monthly interpolation, temporal train/val/test split
- **Modeling**: XGBoost training with expanding-window temporal CV, per-country evaluation, 6-month forecasting, SHAP feature importance, model registry
- **Scenario analysis**: SHAP counterfactual perturbation (8 predefined scenarios), SRP stochastic risk profiling (Gaussian copula, 1000+ correlated shock scenarios), probabilistic risk profiles
- **Validation**: Temporal CV, annual correlation with FAO PoU and World Bank poverty, residual analysis, country bias detection, feature group ablation
- **Visualization**: EDA, model performance, forecasts, scenario waterfalls, risk profiles, residual diagnostics (all read saved results)
- **Dependencies installed** and all imports verified

## Next Steps

1. **Set up API keys**: Add ACLED credentials to `.env`
2. **Run data collection**: `make collect` (or `make collect DEV=1` for quick test)
3. **Run full pipeline**: `make dev` first, then `make all`
4. **Review IPC data quality**: The IPC API structure may need adjustment once real data is returned — the parser may need tuning to match the actual API response format
5. **NDVI data**: May need manual download from FEWS NET if API fallback doesn't work
6. **Hyperparameter tuning**: Optuna integration is referenced but not fully wired — add if baseline results warrant it

## Known Issues

- IPC API response parsing is based on documented format — may need adjustment when first real API call is made
- NDVI collector relies on FEWS NET API which may require manual CSV download as fallback
- Pink Sheet URL may change — check World Bank commodity data page if download fails
- `pycountry` version changed API slightly — ISO3 validation may need adjustment

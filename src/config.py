"""Configuration management — loads YAML configs and .env."""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.constants import ALL_ISO3, DATE_END, DATE_START, DEV_COUNTRIES, DEV_DATE_START

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """Unified configuration loaded from YAML files."""

    dev: bool = False

    # Loaded from YAML
    countries_cfg: dict = field(default_factory=dict)
    features_cfg: dict = field(default_factory=dict)
    model_cfg: dict = field(default_factory=dict)
    paths_cfg: dict = field(default_factory=dict)

    @property
    def country_list(self) -> list[str]:
        if self.dev:
            return DEV_COUNTRIES
        return ALL_ISO3

    @property
    def date_start(self) -> str:
        return DEV_DATE_START if self.dev else DATE_START

    @property
    def date_end(self) -> str:
        return DATE_END

    @property
    def country_details(self) -> list[dict]:
        """Country metadata from countries.yaml, filtered by dev mode."""
        all_countries = self.countries_cfg.get("countries", [])
        iso3_set = set(self.country_list)
        return [c for c in all_countries if c["iso3"] in iso3_set]

    def get_path(self, key: str) -> Path:
        """Resolve a path from paths.yaml relative to project root."""
        # Check top-level and nested keys
        for section in [self.paths_cfg.get("data", {}),
                        self.paths_cfg.get("raw_subdirs", {}),
                        self.paths_cfg.get("outputs", {}),
                        self.paths_cfg]:
            if key in section:
                return PROJECT_ROOT / section[key]
        raise KeyError(f"Path key '{key}' not found in paths.yaml")

    @property
    def xgb_params(self) -> dict:
        """XGBoost parameters, adjusted for dev mode."""
        params = dict(self.model_cfg.get("model", {}).get("params", {}))
        if self.dev:
            dev_overrides = self.model_cfg.get("model", {}).get("dev_params", {})
            params.update(dev_overrides)
        return params

    @property
    def n_scenarios(self) -> int:
        scenarios = self.model_cfg.get("scenarios", {}).get("srp", {})
        if self.dev:
            return scenarios.get("dev_n_scenarios", 100)
        return scenarios.get("n_scenarios", 1000)

    @property
    def config_hash(self) -> str:
        """SHA256 hash of all config files for experiment tracking."""
        content = ""
        for cfg in [self.countries_cfg, self.features_cfg, self.model_cfg, self.paths_cfg]:
            content += yaml.dump(cfg, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:12]


def load_config(dev: bool = False) -> Config:
    """Load all YAML configs and environment variables."""
    load_dotenv(PROJECT_ROOT / ".env")

    config_dir = PROJECT_ROOT / "config"

    def _load_yaml(name: str) -> dict:
        path = config_dir / name
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f) or {}
        logger.warning("Config file not found: %s", path)
        return {}

    cfg = Config(
        dev=dev,
        countries_cfg=_load_yaml("countries.yaml"),
        features_cfg=_load_yaml("features.yaml"),
        model_cfg=_load_yaml("model.yaml"),
        paths_cfg=_load_yaml("paths.yaml"),
    )

    mode = "DEV" if dev else "FULL"
    logger.info("Config loaded [%s]: %d countries, %s to %s",
                mode, len(cfg.country_list), cfg.date_start, cfg.date_end)
    return cfg

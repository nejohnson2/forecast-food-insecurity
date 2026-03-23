.PHONY: all dev collect process train forecast scenarios validate visualize setup clean clean-raw

PYTHON = .venv/bin/python
DEV_FLAG =
ifdef DEV
	DEV_FLAG = --dev
endif

# ── Full Pipeline ────────────────────────────────────────────
all: collect process train forecast scenarios validate visualize

# ── Individual Stages ────────────────────────────────────────
collect:
	$(PYTHON) scripts/01_collect_data.py $(DEV_FLAG)

process:
	$(PYTHON) scripts/02_process_data.py $(DEV_FLAG)

train:
	$(PYTHON) scripts/03_train_model.py $(DEV_FLAG)

forecast:
	$(PYTHON) scripts/04_forecast.py $(DEV_FLAG)

scenarios:
	$(PYTHON) scripts/05_scenarios.py $(DEV_FLAG)

validate:
	$(PYTHON) scripts/06_validate.py $(DEV_FLAG)

visualize:
	$(PYTHON) scripts/07_visualize.py $(DEV_FLAG)

# ── Dev shortcut ─────────────────────────────────────────────
dev:
	$(MAKE) all DEV=1

# ── Setup ────────────────────────────────────────────────────
setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

# ── Clean ────────────────────────────────────────────────────
clean:
	rm -rf data/processed/* data/features/* data/panels/* data/dev/*
	rm -rf outputs/models/* outputs/predictions/* outputs/scenarios/*
	rm -rf outputs/validation/* outputs/figures/*

clean-raw:
	rm -rf data/raw/*

clean-all: clean clean-raw

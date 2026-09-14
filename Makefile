# RMT-Portfolio — developer commands
# Usage: make <target>

PYTHON ?= python

.PHONY: help install test coverage assets spectrum backtest risk robustness figures reproduce clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with all extras in editable mode
	$(PYTHON) -m pip install -e ".[all]"

test:  ## Run the test suite
	$(PYTHON) -m pytest -q

coverage:  ## Run tests with a coverage report
	$(PYTHON) -m pytest -q --cov=src/rmt_portfolio --cov-report=term-missing

assets:  ## Regenerate the README assets (banner, diagram, headline figure)
	$(PYTHON) scripts/make_assets.py

spectrum:  ## Spectral analysis + figure groups A and B
	$(PYTHON) experiments/run_spectrum_analysis.py --universe us_sector_etf
	$(PYTHON) experiments/run_figures.py --group A --group B

backtest:  ## Main backtest on all three universes
	$(PYTHON) experiments/run_main_backtest.py --universe us_sector_etf --tag main
	$(PYTHON) experiments/run_main_backtest.py --universe cn_sector_etf  --tag main
	$(PYTHON) experiments/run_main_backtest.py --universe us_single_stock --window 120 --tag highq

risk:  ## Risk-forecast evaluation (QLIKE) on all three universes
	$(PYTHON) experiments/run_risk_forecast.py --universe us_sector_etf
	$(PYTHON) experiments/run_risk_forecast.py --universe cn_sector_etf
	$(PYTHON) experiments/run_risk_forecast.py --universe us_single_stock --window 120 --tag highq

robustness:  ## All six robustness sweeps (about 7 minutes)
	$(PYTHON) experiments/run_robustness.py --sweep all --universe us_sector_etf

figures:  ## Regenerate all 22 figures
	$(PYTHON) experiments/run_figures.py --group all

reproduce: spectrum backtest risk robustness figures  ## Full reproduction of the paper

clean:  ## Remove caches and build artefacts
	rm -rf .pytest_cache .coverage htmlcov build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +

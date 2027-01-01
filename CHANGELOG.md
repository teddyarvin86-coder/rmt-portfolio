# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-01-01

First public release: the full empirical pipeline, the working paper, and the
335-test suite.

### Added

- **RMT core** (`src/rmt_portfolio/rmt/`)
  - Marchenko–Pastur law: edges λ±, density, numerical CDF, four σ estimators
    (`median_bulk`, `mean_bulk`, `max_eigen`, `cdf_fit`).
  - Seven covariance estimators: `sample`, `ledoit_wolf`, `constant_corr`,
    `rmt_hard`, `rmt_soft`, `rmt_rie` (QuEST nonlinear shrinkage), `factor_model`.
- **Portfolio construction** (`src/rmt_portfolio/portfolio/`)
  - Six allocators: equal weight, inverse variance, minimum variance (cvxpy),
    risk parity / ERC, hierarchical risk parity, max diversification.
  - Diagnostics: risk contributions, effective number of bets, diversification ratio.
- **Backtest engine** (`src/rmt_portfolio/backtest/`)
  - Walk-forward engine with proportional and sqrt-impact costs, no-trade band,
    weight drift; metrics include annualised return, Sharpe, Sortino, drawdown,
    Calmar, VaR/CVaR, turnover.
- **Experiments** (`experiments/`): spectrum analysis, main backtest, risk-forecast
  evaluation (QLIKE), six robustness sweeps, 22 figures.
- **Documentation**: working paper (`docs/working_paper.md`), project landing page (`docs/index.html`),
  quickstart notebook (`notebooks/quickstart.ipynb`).
- **Tests**: 335 tests across `test_mp_law.py`, `test_denoise.py`,
  `test_optimizers.py`, `test_metrics.py`, `test_backtest.py`.
- **CI**: GitHub Actions running the suite on Python 3.10–3.12 and building the
  distribution.

### Fixed

- The RIE Stieltjes transform is solved self-consistently (QuEST fixed point)
  instead of a naive discrete sum — the old version was dominated by the
  regularisation parameter η.
- Ledoit–Wolf constant-correlation intensity no longer collapses to zero.
- `drawdown_series` now includes the first period's drawdown (previously the
  initial wealth level 1.0 was missing from the running peak).
- The 60/40 benchmark keeps a stock/bond structure on the single-stock panel.

### Removed

- The hand-written analytic MP CDF — it was wrong (it returned values > 1) and
  was replaced by the validated numerical integrator.

[1.0.0]: https://github.com/teddyarvin86-coder/rmt-portfolio/releases/tag/v1.0.0

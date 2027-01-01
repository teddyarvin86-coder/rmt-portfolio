<p align="center">
  <img src="assets/banner.png" alt="RMT-Portfolio — Marchenko–Pastur denoising of covariance matrices" width="100%">
</p>

<p align="center">
  <a href="https://github.com/teddyarvin86-coder/rmt-portfolio/actions/workflows/ci.yml"><img src="https://github.com/teddyarvin86-coder/rmt-portfolio/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/tests-335%20passing-brightgreen.svg" alt="Tests"></a>
  <a href="docs/working_paper.md"><img src="https://img.shields.io/badge/paper-working%20paper-blueviolet.svg" alt="Paper"></a>
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://teddyarvin86-coder.github.io/rmt-portfolio/">Live site</a>
</p>

---

**Marchenko–Pastur denoising of the sample covariance matrix — and a walk-forward test of whether it actually helps.**

Seven covariance estimators × six allocators × three markets, evaluated on 78 monthly out-of-sample
rebalances, with transaction costs, turnover, and 335 unit tests. Every number in the paper is
reproducible from a single config file.

---

## TL;DR

- On a 16-asset sector-ETF panel, **7 of 16 sample eigenvalues escape the Marchenko–Pastur bulk** and carry **91.9 % of the variance**. The other nine are statistically indistinguishable from noise.
- **Realised Sharpe ratios cannot tell the estimators apart.** Three markets, three different winners, spreads under 0.06 — the signal-to-noise ratio of a Sharpe estimate is simply too low.
- **Ex-ante risk-forecast quality can.** Under the Patton (2011) QLIKE loss, nonlinear shrinkage (RMT-RIE) is the only estimator that beats the sample covariance in all three markets, and the gain grows with $q = N/T$: **−14.7 % → −15.4 % → −20.5 %**.

> The headline conclusion: **judge a covariance matrix by the risk forecasts it produces, not by the Sharpe ratio of the portfolio it happens to build.**

---

## Contents

- [The idea in one page](#the-idea-in-one-page)
- [Results](#results)
- [Methods](#methods)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Reproducing the paper](#reproducing-the-paper)
- [Tests](#tests)
- [Documentation](#documentation)
- [Citation](#citation)
- [License](#license)

---

## The idea in one page

The Markowitz solution $w^\star \propto \Sigma^{-1}\mu$ is only as good as $\Sigma$ — and $\Sigma$ is not observable. The sample estimate $\hat\Sigma$ is badly conditioned in high dimension: condition numbers run into the thousands, optimal weights are hypersensitive to the input, and a handful of directions absorb enormous positions.

**Random matrix theory provides an exact decision rule.** Marchenko and Pastur (1967) showed that when $N, T \to \infty$ with $N/T \to q$, and the true covariance is the identity (pure noise), the sample eigenvalues are confined to the compact support

$$
\lambda_\pm = \sigma^2\left(1 \pm \sqrt{q}\right)^2, \qquad q = \frac{N}{T}.
$$

Therefore:

> Eigenvalues **well above** $\lambda_+$ carry signal. Eigenvalues **inside** the band are indistinguishable from noise.

This turns the vague question "how should I regularise?" into the geometric question "which eigenvalues escape the MP band?" — which has a closed-form answer.

<p align="center">
  <img src="assets/architecture.png" alt="Pipeline: data → spectrum → covariance models → allocation → walk-forward backtest" width="100%">
</p>

The project implements the whole empirical chain: **data pipeline → RMT spectral analysis → 7 covariance estimators → 6 portfolio optimisers → walk-forward backtest (costs, turnover, drift) → risk-forecast evaluation → robustness sweeps → figures and paper**.

---

## Results

### 1. The spectrum is sparse — 7 / 16 eigenvalues carry 91.9 % of the variance

<p align="center">
  <img src="figures/us_sector_etf/fig_spectrum_mp.png" alt="Marchenko–Pastur bulk and the noisy spectrum" width="88%">
</p>

| Rank | Eigenvalue | Share of variance | Cumulative | Above $\lambda_+$ | Ratio to $\lambda_+$ |
|---:|---:|---:|---:|:--|---:|
| 1 | 8.5999 | 53.75 % | 53.75 % | ✅ | **29.5×** |
| 2 | 2.2957 | 14.35 % | 68.10 % | ✅ | 7.88× |
| 3 | 1.2060 | 7.54 % | 75.63 % | ✅ | 4.14× |
| 4 | 1.0367 | 6.48 % | 82.11 % | ✅ | 3.56× |
| 5 | 0.6084 | 3.80 % | 85.92 % | ✅ | 2.09× |
| 6 | 0.5595 | 3.50 % | 89.41 % | ✅ | 1.92× |
| 7 | 0.4011 | 2.51 % | **91.92 %** | ✅ | 1.38× |
| 8 | 0.2811 | 1.76 % | 93.68 % | ❌ | 0.97× |

**7 of 16 eigenvalues escape the noise band and carry 91.9 % of the variance.** Rank 8 falls back inside the band — that 8 % of variance is not "small signal", it is *directions that cannot be told apart from noise*.

The top eigenvector has a rolling overlap of **0.9987** across 79 windows — the market factor is essentially constant in time.

<p align="center">
  <img src="figures/us_sector_etf/fig_eigenvalue_stability.png" alt="Eigenvalue stability across rolling windows" width="78%">
</p>

### 2. Risk-forecast quality: RMT-RIE is the one clear winner (the core result)

<p align="center">
  <img src="assets/headline_qlike.png" alt="QLIKE loss by market: sample vs RMT-RIE" width="100%">
</p>

Evaluated with the Patton (2011) **QLIKE loss** — the only ranking criterion that remains robust when the volatility proxy is noisy:

| Market | $N$ | $q$ | Sample QLIKE | **RIE QLIKE** | **Improvement** | Sample bias → RIE bias |
|---|---:|---:|---:|---:|---:|:--|
| US sector ETF | 16 | 0.063 | 0.51309 | **0.43789** | **−14.7 %** | +2.4 % → −3.5 % |
| CN sector ETF | 16 | 0.063 | 0.60385 | **0.51087** | **−15.4 %** | +7.7 % → +1.4 % |
| US single stocks | 30 | 0.250 | 0.44648 | **0.35478** | **−20.5 %** | +8.5 % → −1.5 % |

Three markets, two different values of $q$, two different market regimes — **RIE ranks first in all three, and the gain increases monotonically with $q$**. Hard and soft thresholding are essentially indistinguishable from the sample matrix at low $q$; Ledoit–Wolf is the *worst* (uniform shrinkage introduces systematic bias).

### 3. Realised Sharpe barely distinguishes the estimators

| Market | Winner | Spread |
|---|---|---|
| CN sector ETF | `factor_model` | 0.163 – 0.179 |
| US sector ETF | `ledoit_wolf` | 0.386 – 0.447 |
| US single stocks | `sample` | 0.899 – 1.026 |

**Three markets, three different winners, spreads under 0.06.** A realised Sharpe is a ratio of two noisy quantities — its finite-sample signal-to-noise is not large enough to rank high-dimensional estimators.

### 4. Robustness: the threshold position is flat; the noise-scale estimator is not

| $\lambda_+$ multiplier | 0.85 | 0.90 | 1.00 | 1.10 | 1.15 |
|---|---:|---:|---:|---:|---:|
| `rmt_hard` net Sharpe | 0.4020 | 0.3980 | 0.4004 | 0.4030 | 0.4048 |

**Flat** — the spread is below 0.007, so there is no "lucky parameter".

| $\sigma$ estimator | `median_bulk` | `mean_bulk` | `max_eigen` | `cdf_fit` |
|---|---:|---:|---:|---:|
| `rmt_hard` net Sharpe | 0.4004 | 0.3994 | **0.2431** ⚠️ | 0.4011 |
| `rmt_hard` turnover | 5.3 % | 5.1 % | **13.8 %** ⚠️ | 5.1 % |

**Anchoring $\sigma$ on the largest eigenvalue collapses.** The market factor's volatility is large, the threshold gets pushed too high, and almost every direction is declared noise. *The extreme of the spectrum cannot be used to estimate the noise scale — only the bulk can.*

---

## Methods

### 7 covariance estimators

| Key | Method |
|---|---|
| `sample` | Sample covariance (baseline) |
| `ledoit_wolf` | Ledoit–Wolf linear shrinkage to the identity |
| `constant_corr` | Ledoit–Wolf (2003) shrinkage to a constant-correlation target |
| `rmt_hard` | Hard threshold: in-band eigenvalues → their mean |
| `rmt_soft` | Soft threshold: $w_j = (\lambda_j/\lambda_+)^\beta$ convex combination |
| `rmt_rie` | **RIE / QuEST nonlinear shrinkage** |
| `factor_model` | PCA factor model: $k$ principal components + diagonal residual |

### 6 portfolio allocators

`equal_weight` · `inverse_variance` · `minimum_variance` (cvxpy) · `risk_parity` / ERC ·
`hrp` (hierarchical risk parity, correlation distance $d_{ij}=\sqrt{(1-\rho_{ij})/2}$) · `max_diversification`

### Implementation conventions that matter

- **All RMT estimators operate on the correlation scale**, not the covariance scale. The Stieltjes balance condition $1 - q + q\lambda m$ is only valid under unit variance. The pipeline standardises $C = D^{-1}\Sigma D^{-1}$, denoises, then restores $\tilde\Sigma = D\tilde{C}D$. Weights are unaffected, but the mathematics is correct and the numbers are interpretable.
- **The RIE Stieltjes transform is solved self-consistently** (QuEST fixed point), not by a naive discrete sum — see [docs/working_paper.md §4.4](docs/working_paper.md) for the $\eta$-sensitivity table that motivated it.
- **`max_weight: 0.25` is mandatory.** Without a cap the unconstrained minimum-variance portfolio parks 83 % of the book in a single bond ETF (IEF) and the effective number of bets collapses to 1.84.

---

## Quick start

```bash
git clone https://github.com/teddyarvin86-coder/rmt-portfolio.git
cd rmt-portfolio

python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[all]"

# one command: spectrum analysis + main backtest + risk forecast + all figures
python experiments/run_figures.py --group all
```

Minimal example:

```python
from rmt_portfolio.rmt.denoise import denoise
from rmt_portfolio.portfolio.optimizers import allocate, effective_number_of_bets
from rmt_portfolio.data.loader import load_returns

returns, _ = load_returns("us_sector_etf", start="2018-01-01", end="2025-12-31")

# estimate + RMT denoise + full diagnostics in one call
res = denoise(returns, method="rmt_rie")

print(f"noise scale σ        = {res.mp_law.sigma:.4f}")
print(f"MP upper edge λ₊     = {res.mp_law.lambda_plus:.4f}")
print(f"signal eigenvalues   = {res.mp_law.n_signal_eigenvalues(res.eigenvalues_before)}")
print(f"condition number     {res.info['cond_before']:.1f} → {res.info['cond_after']:.1f}")

# feed the denoised matrix to any allocator
port = allocate(res.covariance, method="hrp", max_weight=0.25)
print(f"effective number of bets = {effective_number_of_bets(port.weights, res.covariance):.2f}")
```

> No market data access? The notebook [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) runs on
> synthetic data and needs nothing but the installed package.

---

## Repository layout

```
rmt-portfolio/
├── assets/                          # README banner, pipeline diagram, headline figure
├── config/
│   └── config.yaml                  # single source of truth for every experiment
├── src/rmt_portfolio/
│   ├── rmt/
│   │   ├── mp_law.py                # MP law: edges, density, numeric CDF, σ fit
│   │   └── denoise.py               # 7 estimators + QuEST Stieltjes fixed point
│   ├── portfolio/
│   │   ├── optimizers.py            # 6 allocators + RC / ENB / DR diagnostics
│   │   └── clustering.py            # correlation distance, hierarchical clustering
│   ├── backtest/
│   │   ├── engine.py                # walk-forward engine (costs, band, drift)
│   │   └── metrics.py               # annualised return, Sharpe, drawdown, VaR/CVaR…
│   ├── data/
│   │   ├── loader.py                # akshare pipeline + split detection & repair
│   │   └── universes.py             # three market panels
│   └── config.py                    # config loading and deep merge
├── experiments/
│   ├── run_spectrum_analysis.py     # §5 of the paper
│   ├── run_main_backtest.py         # §6
│   ├── run_risk_forecast.py         # §7 — the core result
│   ├── run_robustness.py            # §8 — 6 robustness sweeps
│   └── run_figures.py               # 22 figures, groups A–E
├── tests/                           # 335 tests
│   ├── test_mp_law.py               # 42
│   ├── test_denoise.py              # 73
│   ├── test_optimizers.py           # 68
│   ├── test_metrics.py              # 53
│   └── test_backtest.py             # 99
├── docs/
│   ├── working_paper.md             # the full working paper (10+ sections)
│   └── index.html                   # project landing page (GitHub Pages)
├── figures/                         # 22 PNG figures + underlying CSV
├── results/                         # every table, CSV + Markdown
└── notebooks/
    └── quickstart.ipynb             # runs on synthetic data, no network needed
```

---

## Reproducing the paper

```bash
# 1. spectral analysis — tables of §5, figure groups A & B
python experiments/run_spectrum_analysis.py --universe us_sector_etf
python experiments/run_figures.py --group A --group B

# 2. main backtest — §6
python experiments/run_main_backtest.py --universe us_sector_etf --tag main
python experiments/run_main_backtest.py --universe cn_sector_etf  --tag main
python experiments/run_main_backtest.py --universe us_single_stock --window 120 --tag highq

# 3. risk-forecast evaluation — §7 (the core result)
python experiments/run_risk_forecast.py --universe us_sector_etf
python experiments/run_risk_forecast.py --universe cn_sector_etf
python experiments/run_risk_forecast.py --universe us_single_stock --window 120 --tag highq

# 4. robustness sweeps — §8 (window / frequency / threshold / cost / sigma / universe)
python experiments/run_robustness.py --sweep all --universe us_sector_etf

# 5. all figures
python experiments/run_figures.py --group all

# 6. tests
pytest
```

| Test file | Tests | Covers |
|---|---:|---|
| `test_mp_law.py` | 42 | MP density / CDF, numerical integration, Stieltjes transform, signal count |
| `test_denoise.py` | 73 | 7 estimators, correlation scaling, RIE fixed point, η-insensitivity |
| `test_optimizers.py` | 68 | 6 allocators, risk contributions, ENB, scale & permutation equivariance |
| `test_metrics.py` | 53 | annualisation, drawdown (incl. first period), VaR/CVaR, turnover |
| `test_backtest.py` | 99 | rebalance schedule, cost models, **no look-ahead**, no-trade band, grid |

### Figure groups

| Group | Topic | Figures | Representative |
|---|---|---:|---|
| **A** | MP spectral structure | 5 | `fig_spectrum_mp`, `fig_eigenvalue_stability` |
| **B** | Effect on the matrix | 3 | `fig_eigen_shrinkage`, `fig_condition_numbers` |
| **C** | Backtest results | 6 | `fig_equity_grid`, `fig_turnover_sharpe` |
| **D** | Risk-model quality | 5 | `fig_forecast_qlike`, `fig_forecast_bias_time` |
| **E** | Robustness | 3 | `fig_robustness_window`, `fig_robustness_threshold` |

---

## Tests

```bash
pytest                                  # all 335
pytest tests/test_backtest.py -q        # one file
pytest --cov=src/rmt_portfolio          # with coverage
```

The suite is not decoration: it caught three real defects during development — a Stieltjes transform that
was not actually self-consistent, a Ledoit–Wolf intensity stuck at zero, and a drawdown series that silently
dropped the first period's loss. All three are documented in
[the "four bugs" section](docs/working_paper.md) of the paper.

---

## Documentation

| Document | What it is |
|---|---|
| [`docs/working_paper.md`](docs/working_paper.md) | The full working paper — abstract, literature, methodology, results, robustness, limitations |
| [`docs/index.html`](docs/index.html) | Project landing page (served at [teddyarvin86-coder.github.io/rmt-portfolio](https://teddyarvin86-coder.github.io/rmt-portfolio/)) |
| [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) | Runnable walkthrough on synthetic data |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to contribute, run tests, and submit a PR |

---

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{tang2026rmtportfolio,
  author       = {Tang, Tianhao},
  title        = {RMT-Portfolio: Marchenko--Pastur Denoising of Covariance Matrices
                  with Risk-Parity Portfolios},
  year         = {2026},
  howpublished = {\url{https://github.com/teddyarvin86-coder/rmt-portfolio}},
  note         = {Working paper and open-source implementation}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is included for GitHub's "Cite this repository" button.

**Key references**

- Marchenko, V. A., & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices.
- Laloux, L., Cizeau, P., Bouchaud, J.-P., & Potters, M. (1999). Noise dressing of financial correlation matrices. *PRL*.
- Ledoit, O., & Wolf, M. (2003, 2004, 2017, 2020). A well-conditioned estimator… / Honey, I shrunk the sample covariance matrix / Nonlinear shrinkage…
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
- López de Prado, M. (2016). Building diversification through hierarchical clustering. *JPM*.
- Maillard, S., Roncalli, T., & Teïletche, J. (2010). The properties of equally weighted risk contribution portfolios. *JPM*.

---

## License

MIT — see [LICENSE](LICENSE). The code and data pipeline are provided for research and educational purposes; nothing here is investment advice.

<p align="center">
<sub>Every number in this repository is generated by the code in it — run the commands above and check.</sub>
</p>

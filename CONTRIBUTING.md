# Contributing

Thanks for your interest! This is a research codebase — the bar for a change is
"the numbers stay correct and the paper stays reproducible". Bug reports,
methodological corrections and new estimators are all welcome.

## Reporting a bug

Open an issue using the **Bug report** template. The single most useful thing you
can include is a minimal reproducible example, plus the commit hash and your
Python version.

If the bug is about a **number** (a Sharpe ratio, a QLIKE loss, an eigenvalue),
please also say which table in `docs/working_paper.md` you are comparing against —
those tables are the reference values.

## Development setup

```bash
git clone https://github.com/teddyarvin86-coder/rmt-portfolio.git
cd rmt-portfolio

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

Run the tests before and after your change:

```bash
pytest                              # all 335
pytest tests/test_denoise.py -q     # one module
pytest --cov=src/rmt_portfolio      # with coverage
```

The suite takes well under a minute on a laptop — there is no excuse to skip it.

## Project conventions

A few rules matter more than style here:

1. **No look-ahead.** The backtest is strictly walk-forward: at rebalance date
   `t`, the covariance uses `[t - T, t)` and the realised return uses `[t, t + h)`.
   If you touch `backtest/engine.py`, keep `test_future_data_does_not_change_past_weights`
   passing.
2. **RMT estimators work on the correlation scale.** Standardise, denoise, rescale
   (`info["scale"] == "correlation"`). The Stieltjes balance `1 - q + q λ m` is only
   valid at unit variance.
3. **Do not invent numbers.** Any figure or table quoted in the docs must come
   from `results/` or `figures/`. If a number changes, regenerate the artefacts and
   say so in the PR.
4. **Every estimator / allocator goes through the registry.** Add it to
   `ESTIMATORS` or `ALLOCATORS`, write a test that checks its universal properties
   (symmetry / PSD for covariances; weights sum to one and are long-only for
   allocators), and it will be picked up by the sweeps automatically.
5. **Fix the cause, not the symptom.** If a test fails because the implementation
   was wrong, change the implementation and add a regression test — do not relax
   the test.

## Code style

- `from __future__ import annotations` at the top of new modules.
- Type hints on public functions; numpydoc-style docstrings.
- No unused imports; `pytest` and the existing modules are the style reference.

## Submitting a pull request

1. Fork the repo and create a branch: `git checkout -b fix/ledoit-wolf-intensity`.
2. Make the change, add tests, run `pytest`.
3. Open the PR using the template; describe **why** the change is needed and
   which paper section it affects (if any).

Small, focused PRs get merged faster than large ones. A PR that changes a
published number will be reviewed against `results/` — please mention the old
and the new value.

## Reporting a security issue

Please do not open a public issue — see [SECURITY.md](SECURITY.md).

## Code of conduct

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

# 📈 Financial Analytics Studio

[![CI](https://github.com/<your-username>/financial-analytics-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/financial-analytics-studio/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://<your-app-name>.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A modular Streamlit workbench for financial analytics coursework and experimentation: upload a dataset, pick a module, run the analysis, and export the results as a Word report.

> **Academic prototype.** Outputs are analytical estimates for learning and exploration — not investment, trading or credit-decision advice.

## Modules

| Module | What it does |
|---|---|
| **Data Manager** | Upload CSV/XLSX (with worksheet and header-row choice) or load a bundled sample; preview, missing-value counts, CSV download. |
| **Machine Learning** | Compares Decision Tree, Random Forest, Extra Trees and Hist Gradient Boosting (plus XGBoost / CatBoost when installed) for classification or regression. Holdout metrics, best-model selection, confusion matrix and permutation feature importance. Numeric and categorical features are handled and imputed inside the training pipeline. |
| **Econometrics — ARDL** | Automatic lag selection (AIC / BIC / HQIC) via `statsmodels`, per-variable long-run multipliers, ADF unit-root tests on every series, optional chronological sort. |
| **Portfolio Analytics** | Long-only minimum-variance and maximum-Sharpe optimisation, equal-weight benchmark, efficient frontier, cumulative returns, historical VaR / CVaR, skewness and kurtosis. |
| **Algorithmic Trading** | Moving-average trend strategy filtered by RSI, backtested with a one-period signal lag and turnover-based transaction costs; equity curve vs buy-and-hold, drawdown, trade log. |
| **Banking Analysis** | Parses Bloomberg-style "financial highlights" sheets into a tidy metric × period table, flags estimate periods and charts selected metrics. |
| **Export Report** | Builds a Word (.docx) report from every analysis completed in the session. |

## Quick start

```bash
git clone https://github.com/<your-username>/financial-analytics-studio.git
cd financial-analytics-studio

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Requires Python 3.11 or newer. XGBoost and CatBoost are optional: if they fail to install (or you remove them from `requirements.txt`) the app simply runs without them.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers the numerical modules (including recovery of known ARDL multipliers and exact portfolio/backtest identities) and clicks through every Streamlit page with Streamlit's `AppTest`.

## Data expectations

| Module | Expected shape |
|---|---|
| ML | One row per observation, one target column, any mix of numeric and categorical predictors. At least 30 labelled rows. Classification targets with more than 20 distinct values are rejected as "looks continuous". |
| ARDL | One row per period, numeric columns. Rows must be in chronological order — or pick a column in **Sort rows by**. At least 25 complete observations; rows with missing values are dropped (and reported). |
| Portfolio | Wide matrix of periodic **decimal** returns (0.01 = 1%), one column per asset, aligned rows. At least 2 assets and 30 observations. Prices or percentage-point values are rejected. |
| Trading | A date column and a positive close / adjusted-close column. Rows are sorted by date automatically; you need at least *long MA + 20* valid prices. |
| Banking | A Bloomberg-style worksheet: metric names in column A, field mnemonics in column B, period labels (`FY 2024`, …) in a header row, values to the right. Load it with **First row contains column names** *unticked*, or just use the bundled sample. |

## How it works

- **ML** — 75/25 stratified holdout (adjustable). Primary metric is ROC-AUC (classification) or RMSE (regression); ROC-AUC falls back to weighted F1 when it can't be computed. Tree models use class weighting; boosters use library defaults. Hyperparameters are sensible baselines, not tuned.
- **ARDL** — `ardl_select_order(..., trend='c', glob=False)`. Long-run multiplier for *x* is `Σβ(x) / (1 − Σα)`; it is reported as undefined if `Σα ≥ 1`. Variables the lag search drops are flagged rather than reported as zero.
- **Portfolio** — SLSQP with weights in [0, 1] summing to 1. Expected returns and covariance are annualised sample estimates, which are noisy; weights can be unstable. The frontier is solved for 40 target returns between the lowest and highest asset mean.
- **Trading** — Enter long when `short MA > long MA` and `RSI(14) < 70`; stay long while `short MA > long MA`; exit otherwise. Position = previous period's signal (no look-ahead); each unit of turnover costs the chosen fee. No shorting, slippage, taxes or corporate-action handling.
- **Banking** — Repeated labels such as `Margin %` are prefixed with the metric they belong to (`Net Income, Adj · Margin %`).

## Project structure

```
├── app.py                  # Streamlit UI
├── analytics/              # Pure-Python logic, no Streamlit imports
│   ├── data.py  ml.py  ardl.py  portfolio.py  trading.py  banking.py  reporting.py
├── tests/                  # pytest: unit tests + Streamlit AppTest flows
├── sample_data/            # Bundled demo workbooks
├── examples/               # Reference notebooks (Colab) the modules were modelled on
├── .streamlit/config.toml  # Theme and server settings
├── requirements.txt  requirements-dev.txt
└── DEPLOYMENT.md
```

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for the Streamlit Community Cloud steps and troubleshooting.

## Limitations

- Single-split holdout evaluation; no cross-validation, tuning or out-of-time validation.
- ARDL does not include a bounds test, cointegration test or residual diagnostics — use the ADF table and your own diagnostics before interpreting multipliers.
- The Bloomberg-style parser targets the layout of the bundled IDFC sheet; other Bloomberg exports may need adjustments.
- `examples/IDFC_portfolio_reference.ipynb` loads a `Bank_Returns_FY22_to_FY26.csv` file that is **not** included; upload your own returns matrix to the Portfolio module.
- `sample_data/FAnalytics.xlsx` contains Bloomberg exercise extracts and a ticker list, not a daily price panel.

## Data and licensing

Code is released under the [MIT License](LICENSE). The bundled sample workbooks are small extracts from a university Bloomberg exercise, included for demonstration only; Bloomberg data remains subject to its own terms, so replace them with your own data before redistributing.

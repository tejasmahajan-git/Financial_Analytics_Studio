from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analytics.ardl import run_ardl
from analytics.banking import banking_dashboard
from analytics.data import arrow_safe, guess_date_column, sort_by_time
from analytics.ml import run_tree_models
from analytics.portfolio import run_portfolio
from analytics.reporting import make_report
from analytics.trading import run_trading

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data" / "IDFC Bank Group 7.xlsx"


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope="module")
def tabular(rng):
    n = 300
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                       "sector": rng.choice(list("ABCDEFGHIJ"), n), "flag": rng.choice(["x", "y", None], n)})
    df["cls"] = (df.a + .5 * df.b + rng.normal(scale=.5, size=n) > 0).astype(int)
    df["reg"] = 2 * df.a + df.b + rng.normal(size=n)
    df["multi"] = rng.choice(["lo", "mid", "hi"], n)
    return df


# ---- machine learning -------------------------------------------------------------------------
@pytest.mark.parametrize("target,task", [("cls", "classification"), ("reg", "regression"), ("multi", "classification")])
def test_ml_handles_categorical_features(tabular, target, task):
    res = run_tree_models(tabular, target, ["a", "b", "sector", "flag"], task)
    assert {"Decision Tree", "Random Forest", "Extra Trees", "Hist Gradient Boosting"} <= set(res["metrics"]["Model"])
    assert res["best_model"] in set(res["metrics"]["Model"])
    assert res["importance"] is not None
    assert (res["confusion"] is not None) == (task == "classification")


def test_ml_importance_finds_real_signal(tabular):
    imp = run_tree_models(tabular, "reg", ["a", "b", "sector"], "regression")["importance"]
    assert list(imp["Feature"][:2]) == ["a", "b"]


def test_ml_validation(tabular):
    with pytest.raises(ValueError, match="continuous"):
        run_tree_models(tabular, "reg", ["a"], "classification")
    with pytest.raises(ValueError, match="at least one feature"):
        run_tree_models(tabular, "cls", [], "classification")
    with pytest.raises(ValueError, match="target column cannot"):
        run_tree_models(tabular, "cls", ["cls", "a"], "classification")


# ---- ARDL -------------------------------------------------------------------------------------
def test_ardl_recovers_long_run_multiplier(rng):
    n = 400
    x = np.cumsum(rng.normal(size=n)) * .1 + rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .5 * y[t - 1] + .8 * x[t] + .3 * x[t - 1] + rng.normal(scale=.2)
    df = pd.DataFrame({"GDP growth": y, "M1 supply": x, "noise": rng.normal(size=n)})
    res = run_ardl(df, "GDP growth", ["M1 supply", "noise"], 3, 2)
    lr = res["long_run"].set_index("Variable")
    assert lr.loc["M1 supply", "Long-run multiplier"] == pytest.approx(2.2, abs=.3)  # (0.8+0.3)/(1-0.5)
    assert lr.loc["noise", "Comment"] == "Dropped by lag selection"
    assert np.isnan(lr.loc["noise", "Long-run multiplier"])
    assert len(res["adf"]) == 3


def test_ardl_validation(rng):
    df = pd.DataFrame({"y": rng.normal(size=10), "x": rng.normal(size=10)})
    with pytest.raises(ValueError, match="at least 25"):
        run_ardl(df, "y", ["x"])
    with pytest.raises(ValueError, match="at least one"):
        run_ardl(df, "y", [])


# ---- portfolio --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def returns(rng):
    return pd.DataFrame(rng.normal([.0005, .0003, .0004], [.01, .008, .012], size=(500, 3)), columns=list("ABC"))


def test_portfolio_weights_and_cumulative(returns):
    res = run_portfolio(returns, 252, .02)
    w = res["weights"]
    assert w.iloc[:, 1:].sum().tolist() == pytest.approx([1, 1])
    assert (w.iloc[:, 1:] >= -1e-9).all().all()
    assert res["max_sharpe"] >= res["summary"].set_index("Portfolio").loc["Equal weight", "Sharpe ratio"] - 1e-6
    # cumulative return must include the very first period
    assert res["cumulative"].iloc[0].tolist() == pytest.approx(returns.iloc[0].tolist())
    assert res["cumulative"].iloc[-1].tolist() == pytest.approx(((1 + returns).prod() - 1).tolist())
    assert len(res["frontier"]) > 10


def test_portfolio_rejects_percent_inputs(returns):
    with pytest.raises(ValueError, match="decimal returns"):
        run_portfolio(returns * 1000)


# ---- trading ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def prices(rng):
    return pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=600),
                         "Close": 100 * np.exp(np.cumsum(rng.normal(.0006, .012, 600)))})


def test_trading_trades_alternate_and_fees_matter(prices):
    res = run_trading(prices, "Date", "Close")
    acts = res["trades"]["Action"].tolist()
    assert acts and acts[0] == "Buy" and all(a != b for a, b in zip(acts, acts[1:]))
    assert run_trading(prices, "Date", "Close", fee=0)["total_return"] > res["total_return"]
    assert 0 <= res["exposure"] <= 1 and res["max_drawdown"] <= 0


def test_trading_validation(prices):
    with pytest.raises(ValueError, match="smaller than the long"):
        run_trading(prices, "Date", "Close", short=60, long=50)
    with pytest.raises(ValueError, match="at least"):
        run_trading(prices.head(30), "Date", "Close")
    bad = prices.copy(); bad.loc[5, "Close"] = -1
    with pytest.raises(ValueError, match="positive"):
        run_trading(bad, "Date", "Close")


def test_trading_sorts_unsorted_dates(prices):
    shuffled = prices.sample(frac=1, random_state=1)
    assert run_trading(shuffled, "Date", "Close")["total_return"] == pytest.approx(run_trading(prices, "Date", "Close")["total_return"])


# ---- banking ----------------------------------------------------------------------------------
def test_banking_parser_on_bundled_sample():
    tidy = banking_dashboard(pd.read_excel(SAMPLE, header=None))
    assert tidy.groupby(["Metric", "Period"], observed=True).size().max() == 1   # no ambiguous 'Margin %'
    assert "Net Income, Adj · Margin %" in set(tidy["Metric"])
    assert tidy.loc[tidy["Period"] == "FY 2027 Est", "Estimate"].all()
    assert list(tidy["Period"].cat.categories)[:2] == ["FY 2015", "FY 2016"]


def test_banking_parser_rejects_wrong_layout():
    with pytest.raises(ValueError):
        banking_dashboard(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))


# ---- data helpers & report --------------------------------------------------------------------
def test_data_helpers():
    df = pd.DataFrame({"when": ["2021-03-01", "2020-01-01"], "v": [2, 1]})
    assert sort_by_time(df, "when")["v"].tolist() == [1, 2]
    assert guess_date_column(df) == 0
    mixed = pd.DataFrame({"m": [1, "a", 2.5]})
    assert arrow_safe(mixed)["m"].tolist() == ["1", "a", "2.5"]


def test_report_contains_every_module(tabular, rng, returns, prices):
    n = 200
    x = rng.normal(size=n); y = .5 * np.roll(x, 1) + x + rng.normal(size=n)
    results = {
        "Machine Learning": run_tree_models(tabular, "cls", ["a", "b"], "classification"),
        "ARDL": run_ardl(pd.DataFrame({"y": y, "x": x}), "y", ["x"]),
        "Portfolio": run_portfolio(returns),
        "Trading": run_trading(prices, "Date", "Close"),
        "Banking": banking_dashboard(pd.read_excel(SAMPLE, header=None)),
    }
    blob = make_report("Test report", results)
    assert blob[:2] == b"PK" and len(blob) > 10_000

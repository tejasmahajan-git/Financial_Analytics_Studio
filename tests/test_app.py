"""End-to-end smoke tests: every page renders and the main flows run without exceptions."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Overview", "Data Manager", "Machine Learning", "Econometrics — ARDL", "Portfolio Analytics",
         "Algorithmic Trading", "Banking Analysis", "Export Report"]


@pytest.fixture()
def app():
    return AppTest.from_file(APP, default_timeout=120).run()


def goto(at, page):
    at.sidebar.radio[0].set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_data(app, page):
    goto(app, page)
    assert not app.exception


def test_banking_page_with_bundled_sample(app):
    goto(app, "Banking Analysis")
    assert not app.exception and not app.error
    assert "Banking" in app.session_state.results


def test_sample_load_then_report_page(app):
    goto(app, "Data Manager")
    app.selectbox[0].set_value("IDFC Bank Group 7.xlsx").run()
    assert not app.exception and app.session_state.dataset.shape == (26, 17)
    goto(app, "Banking Analysis")
    goto(app, "Export Report")
    assert not app.exception and not app.error


def test_ml_flow_with_loaded_data(app):
    goto(app, "Data Manager")
    app.selectbox[0].set_value("FAnalytics.xlsx").run()          # not meant for ML: must fail gracefully
    goto(app, "Machine Learning")
    app.button[0].click().run()
    assert not app.exception


@pytest.fixture()
def synthetic():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(3)
    n = 400
    x = np.cumsum(rng.normal(size=n)) * .1 + rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .5 * y[t - 1] + .8 * x[t] + rng.normal(scale=.3)
    return pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=n), "Adj Close": 100 * np.exp(np.cumsum(rng.normal(.0005, .01, n))),
        "ret_A": rng.normal(.0004, .01, n), "ret_B": rng.normal(.0003, .008, n), "ret_C": rng.normal(.0005, .012, n),
        "Y": y, "X": x, "sector": rng.choice(list("ABCD"), n)})


def run_module(at, df, page):
    at.session_state["dataset"] = df
    at.session_state["dataset_label"] = "synthetic"
    goto(at, page)
    primary = [b for b in at.button if b.proto.type == "primary"]
    assert primary, f"no run button on {page}"
    primary[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("page,key", [("Econometrics — ARDL", "ARDL"), ("Portfolio Analytics", "Portfolio"),
                                       ("Algorithmic Trading", "Trading")])
def test_module_click_through(app, synthetic, page, key):
    run_module(app, synthetic, page)
    assert key in app.session_state.results


def test_ml_click_through_with_categorical_target_and_features(app, synthetic):
    synthetic["up"] = (synthetic["ret_A"] > 0).astype(int)
    app.session_state["dataset"], app.session_state["dataset_label"] = synthetic, "synthetic"
    goto(app, "Machine Learning")
    app.selectbox[0].set_value("up").run()
    app.multiselect[0].set_value(["ret_B", "ret_C", "sector"]).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "Machine Learning" in app.session_state.results


def test_results_cleared_when_dataset_changes(app, synthetic):
    run_module(app, synthetic, "Portfolio Analytics")
    assert app.session_state.results
    goto(app, "Data Manager")
    app.selectbox[0].set_value("IDFC Bank Group 7.xlsx").run()
    assert "Portfolio" not in app.session_state.results

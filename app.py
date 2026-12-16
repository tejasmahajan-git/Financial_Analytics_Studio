from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from analytics.ardl import run_ardl
from analytics.banking import banking_dashboard
from analytics.data import (arrow_safe, guess_date_column, guess_price_column, load_file,
                            numeric_columns, sheet_names, sort_by_time)
from analytics.ml import run_tree_models
from analytics.portfolio import run_portfolio
from analytics.reporting import make_report
from analytics.trading import run_trading

SAMPLE_DIR = Path(__file__).parent / "sample_data"
IDFC_SAMPLE = "IDFC Bank Group 7.xlsx"

st.set_page_config(page_title="Financial Analytics Studio", page_icon="📈", layout="wide")
st.title("📈 Financial Analytics Studio")
st.caption("A modular financial analytics workbench · Python + Streamlit")

MODULES = ["Overview", "Data Manager", "Machine Learning", "Econometrics — ARDL", "Portfolio Analytics",
           "Algorithmic Trading", "Banking Analysis", "Export Report"]
with st.sidebar:
    st.header("Workspace")
    page = st.radio("Choose a module", MODULES)
    st.divider()
    st.caption("Upload a dataset in Data Manager, or use one of the supplied sample workbooks.")

st.session_state.setdefault("dataset", None)
st.session_state.setdefault("dataset_label", None)
st.session_state.setdefault("results", {})


def get_data():
    return st.session_state.dataset


def show(df, **kwargs):
    st.dataframe(arrow_safe(df), width="stretch", **kwargs)


def set_dataset(df, label):
    """Store the dataset; results computed on a previous dataset are discarded."""
    if st.session_state.dataset_label != label:
        st.session_state.results = {}
    st.session_state.dataset, st.session_state.dataset_label = df, label


# ----------------------------------------------------------------------------------------------
if page == "Overview":
    st.subheader("Your financial analytics workspace")
    cols = st.columns(3)
    blurbs = [("Machine Learning", "Decision Tree, Random Forest, Extra Trees, Hist Gradient Boosting — plus XGBoost and CatBoost when installed"),
              ("Econometrics", "ARDL estimation with lag selection, long-run multipliers and unit-root checks"),
              ("Portfolio & Trading", "Risk, long-only optimisation, technical indicators and backtesting")]
    for c, (title, desc) in zip(cols, blurbs):
        with c:
            st.markdown(f"### {title}")
            st.write(desc)
    st.info("Recommended workflow: upload data → inspect and clean → select a module → run analysis → interpret outputs → export a report.")
    st.markdown("#### Included sample files")
    st.write("`sample_data/IDFC Bank Group 7.xlsx` — IDFC First Bank historical financial highlights (Banking Analysis).")
    st.write("`sample_data/FAnalytics.xlsx` — Bloomberg exercise extracts and FTSE 100 ticker list.")
    st.warning("The sample workbooks are not interchangeable: ARDL requires an ordered time series; portfolio optimisation requires a matrix "
               "of asset returns; trading requires dated prices. The app validates these separately.")

# ----------------------------------------------------------------------------------------------
elif page == "Data Manager":
    st.subheader("Data Manager")
    upload = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    sample = st.selectbox("Or load a supplied sample", ["— choose —", IDFC_SAMPLE, "FAnalytics.xlsx"])
    df, label = None, None
    try:
        if upload is not None:
            sheet = 0
            if upload.name.lower().endswith(".xlsx"):
                sheet = st.selectbox("Worksheet", sheet_names(upload))
            header = st.checkbox("First row contains column names", value=True, key=f"hdr::{upload.name}",
                                 help="Untick for Bloomberg-style sheets whose layout must be preserved (needed by Banking Analysis).")
            df, label = load_file(upload, sheet, header), f"{upload.name}|{sheet}|{header}"
        elif sample != "— choose —":
            path = SAMPLE_DIR / sample
            sheet = st.selectbox("Worksheet", pd.ExcelFile(path).sheet_names)
            header = st.checkbox("First row contains column names", value=not sample.startswith("IDFC"), key=f"hdr::{sample}")
            df, label = pd.read_excel(path, sheet_name=sheet, header=0 if header else None), f"{sample}|{sheet}|{header}"
    except Exception as e:
        st.error(f"Could not read the file: {e}")
    if df is not None:
        set_dataset(df, label)
        st.success(f"Loaded {df.shape[0]:,} rows × {df.shape[1]:,} columns")
        show(df.head(30))
        a, b, c = st.columns(3)
        a.metric("Rows", f"{len(df):,}"); b.metric("Columns", len(df.columns)); c.metric("Missing cells", int(df.isna().sum().sum()))
        st.download_button("Download loaded data as CSV", df.to_csv(index=False).encode(), "loaded_data.csv", "text/csv")
    elif get_data() is not None:
        st.caption(f"Currently loaded: {st.session_state.dataset_label.split('|')[0]}")
        show(get_data().head(30))

# ----------------------------------------------------------------------------------------------
elif page == "Machine Learning":
    st.subheader("Tree-based machine learning")
    st.write("Train and compare Decision Tree, Random Forest, Extra Trees and Hist Gradient Boosting models "
             "(plus XGBoost/CatBoost when those packages are installed) as classifiers or regressors.")
    df = get_data()
    if df is None:
        st.warning("Load a dataset in Data Manager first.")
    else:
        target = st.selectbox("Target column", df.columns)
        task = st.radio("Problem type", ["Classification", "Regression"], horizontal=True)
        candidates = [c for c in df.columns if c != target]
        features = st.multiselect("Feature columns", candidates, default=candidates[:min(8, len(candidates))])
        test_size = st.slider("Test set proportion", .15, .40, .25, .05)
        seed = st.number_input("Random seed", 1, 9999, 42)
        if st.button("Run model comparison", type="primary"):
            try:
                with st.spinner("Training and evaluating models..."):
                    result = run_tree_models(df, target, features, task.lower(), test_size, int(seed))
                st.session_state.results["Machine Learning"] = result
                st.success(f"Model run completed ({result['n_train']:,} training rows, {result['n_test']:,} test rows).")
                show(result["metrics"].round(4))
                st.write(f"Best model by {result['primary_metric']}: **{result['best_model']}**")
                st.bar_chart(result["metrics"].set_index("Model")[result["primary_metric"]])
                if result.get("importance") is not None:
                    st.subheader("Feature importance (permutation, holdout)")
                    show(result["importance"].round(4))
                if result.get("confusion") is not None:
                    st.subheader("Confusion matrix (best model)")
                    show(result["confusion"])
                st.caption(result["notes"])
            except Exception as e:
                st.error(str(e))

# ----------------------------------------------------------------------------------------------
elif page == "Econometrics — ARDL":
    st.subheader("Autoregressive Distributed Lag (ARDL)")
    df = get_data()
    if df is None:
        st.warning("Load a dataset first.")
    else:
        cols = numeric_columns(df)
        if len(cols) < 2:
            st.error("ARDL needs at least two numeric series.")
        else:
            ycol = st.selectbox("Dependent variable (Y)", cols)
            others = [c for c in cols if c != ycol]
            xcols = st.multiselect("Exogenous variable(s) (X)", others, default=others[:1])
            order_col = st.selectbox("Sort rows by (optional)", ["— rows are already in time order —"] + list(df.columns))
            p = st.slider("Maximum dependent-variable lag", 1, 8, 2)
            q = st.slider("Maximum exogenous lag", 0, 8, 2)
            criterion = st.selectbox("Lag selection criterion", ["aic", "bic", "hqic"])
            if st.button("Estimate ARDL", type="primary"):
                try:
                    data = df if order_col.startswith("—") else sort_by_time(df, order_col)
                    result = run_ardl(data, ycol, xcols, p, q, criterion)
                    st.session_state.results["ARDL"] = result
                    st.write("Selected lags —", result["model_order"])
                    a, b, c = st.columns(3)
                    a.metric("Observations", result["nobs"]); b.metric("AIC", f"{result['aic']:.2f}"); c.metric("BIC", f"{result['bic']:.2f}")
                    if result["dropped_rows"]:
                        st.warning(f"{result['dropped_rows']} row(s) with missing values were dropped; gaps in a time series can distort lag structure.")
                    st.subheader("Long-run multipliers")
                    show(result["long_run"])
                    st.subheader("Unit-root (ADF) tests on levels")
                    show(result["adf"])
                    with st.expander("Full model summary"):
                        st.text(result["summary"])
                    st.caption("The long-run multiplier is Σ(distributed-lag coefficients) / (1 − Σ AR coefficients). ARDL tolerates a mix of I(0) and I(1) "
                               "series but not I(2); check the ADF results, residual diagnostics and specification before interpreting.")
                except Exception as e:
                    st.error(str(e))

# ----------------------------------------------------------------------------------------------
elif page == "Portfolio Analytics":
    st.subheader("Portfolio risk and optimisation")
    df = get_data()
    if df is None:
        st.warning("Load a wide matrix of asset returns (rows = dates, columns = assets) in Data Manager.")
    else:
        cols = numeric_columns(df)
        return_like = [c for c in cols if df[c].abs().max() <= 1]  # prices / percentages are not decimal returns
        assets = st.multiselect("Asset return columns", cols, default=(return_like or cols)[:5])
        periods = st.number_input("Periods per year", 1, 366, 252, help="252 daily, 52 weekly, 12 monthly")
        rf = st.number_input("Annual risk-free rate", value=0.0, step=0.005, format="%.4f", help="Decimal, e.g. 0.05 = 5%")
        if st.button("Run portfolio analysis", type="primary"):
            try:
                result = run_portfolio(df[assets], int(periods), float(rf))
                st.session_state.results["Portfolio"] = result
                a, b, c = st.columns(3)
                a.metric("Max Sharpe", f"{result['max_sharpe']:.3f}"); b.metric("Min volatility (annualised)", f"{result['min_volatility']:.2%}"); c.metric("Assets", len(assets))
                st.subheader("Portfolio comparison")
                show(result["summary"].round(4))
                st.subheader("Optimised weights (long-only)")
                show(result["weights"].round(4))
                st.subheader("Efficient frontier (optimised)")
                if len(result["frontier"]):
                    st.line_chart(result["frontier"].set_index("Volatility")["Return"])
                else:
                    st.info("The frontier solver found no feasible points for this set of assets.")
                st.subheader("Cumulative returns")
                st.line_chart(result["cumulative"])
                st.subheader("Risk statistics")
                show(result["risk"].round(4))
                st.caption("VaR/CVaR are historical 5% quantile and tail-mean of per-period returns (negative = loss). "
                           "Expected returns are arithmetic sample means, which are noisy estimates; optimised weights can be unstable.")
            except Exception as e:
                st.error(str(e))

# ----------------------------------------------------------------------------------------------
elif page == "Algorithmic Trading":
    st.subheader("Technical strategies and historical backtesting")
    df = get_data()
    if df is None:
        st.warning("Load a dated price series first.")
    else:
        date_col = st.selectbox("Date column", df.columns, index=guess_date_column(df))
        price_options = [c for c in df.columns if c != date_col]
        price_col = st.selectbox("Adjusted/close price column", price_options, index=guess_price_column(df, date_col))
        short = st.slider("Short moving average", 2, 100, 20)
        long = st.slider("Long moving average", 5, 250, 50)
        fee = st.number_input("Transaction cost per unit of turnover", 0.0, 0.02, 0.001, format="%.4f", help="0.001 = 0.1% per buy or sell")
        if st.button("Backtest MA + RSI strategy", type="primary"):
            try:
                result = run_trading(df, date_col, price_col, short, long, float(fee))
                st.session_state.results["Trading"] = result
                a, b, c, d = st.columns(4)
                a.metric("Strategy total return", f"{result['total_return']:.2%}"); b.metric("Buy & hold", f"{result['buy_hold']:.2%}")
                c.metric("Max drawdown", f"{result['max_drawdown']:.2%}"); d.metric("Round trips", result["n_trades"])
                st.line_chart(result["equity"].set_index("Date")[["Strategy", "Buy & Hold"]])
                st.line_chart(result["indicators"].set_index("Date")[["RSI", "Short MA", "Long MA"]])
                st.subheader("Most recent trades")
                show(result["trades"].tail(30))
                st.caption("Rule: enter long when the short MA is above the long MA and RSI(14) < 70; hold while the short MA stays above the long MA; exit otherwise. "
                           "Signals are lagged one period to avoid look-ahead.")
                st.warning("Educational historical backtest only. It is not investment advice and does not guarantee future performance. "
                           "Results depend on data quality, execution assumptions and transaction costs.")
            except Exception as e:
                st.error(str(e))

# ----------------------------------------------------------------------------------------------
elif page == "Banking Analysis":
    st.subheader("Banking financial statement analysis")
    source = st.radio("Data source", ["Bundled IDFC sample", "Dataset from Data Manager"], horizontal=True)
    raw = pd.read_excel(SAMPLE_DIR / IDFC_SAMPLE, header=None) if source.startswith("Bundled") else get_data()
    if raw is None:
        st.warning("Load a Bloomberg-style workbook in Data Manager (untick 'First row contains column names'), or use the bundled sample.")
    else:
        try:
            tidy = banking_dashboard(raw)
        except Exception as e:
            st.error(str(e))
            tidy = None
        if tidy is not None:
            st.session_state.results["Banking"] = tidy
            st.caption("Parsed from a Bloomberg-style extract. Values are in the units given in the worksheet header (e.g. millions of INR); "
                       "ratios and growth rows are percentages. Periods ending in 'Est' are Bloomberg estimates.")
            metrics = list(dict.fromkeys(tidy["Metric"]))
            chosen = st.multiselect("Metrics to chart", metrics, default=metrics[:3])
            include_est = st.checkbox("Include estimate periods", value=True)
            view = tidy[tidy["Metric"].isin(chosen)]
            if not include_est:
                view = view[~view["Estimate"]]
            order = [str(p) for p in tidy["Period"].cat.categories]
            plot = view.assign(Period=view["Period"].astype(str))
            for is_pct, name in [(False, "Absolute values"), (True, "Percentages")]:
                part = plot[plot["Metric"].str.contains("%") == is_pct]
                if len(part):
                    st.markdown(f"**{name}**")
                    chart = (alt.Chart(part).mark_line(point=True)
                             .encode(x=alt.X("Period:N", sort=order), y=alt.Y("Value:Q"), color="Metric:N",
                                     tooltip=["Metric", "Period", "Value"]))
                    st.altair_chart(chart, width="stretch")
            st.subheader("Metric × period table")
            wide = tidy.pivot_table(index="Metric", columns="Period", values="Value", aggfunc="first", observed=True)
            show(wide.reindex(metrics))
            with st.expander("Long-form data"):
                show(tidy)

# ----------------------------------------------------------------------------------------------
elif page == "Export Report":
    st.subheader("Generate an analysis report")
    st.write("The report includes the analyses completed in this session. Run one or more modules first.")
    if not st.session_state.results:
        st.info("No model results yet.")
    else:
        st.write("Completed modules:", ", ".join(st.session_state.results.keys()))
        title = st.text_input("Report title", "Financial Analytics Results")
        try:
            docx = make_report(title, st.session_state.results)
            st.download_button("Download Word report", docx, "financial_analytics_report.docx",
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document", type="primary")
        except Exception as e:
            st.error(f"Could not build the report: {e}")

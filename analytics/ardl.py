"""ARDL estimation with automatic lag selection and long-run multipliers."""
import re
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.ardl import ardl_select_order
from statsmodels.tsa.stattools import adfuller


def _lags(params, name):
    """Lag indices of `name` that appear in the fitted model (e.g. 'X.L0', 'X.L1' -> [0, 1])."""
    pat = re.compile(rf"^{re.escape(name)}\.L(\d+)$")
    return sorted(int(m.group(1)) for n in params.index if (m := pat.match(str(n))))


def _adf_table(data):
    rows = []
    for c in data.columns:
        try:
            with warnings.catch_warnings():  # statsmodels 0.15 warns about a future return-type change
                warnings.simplefilter("ignore", FutureWarning)
                out = adfuller(data[c], autolag="AIC")
            stat, p = out[0], out[1]
            rows.append({"Series": c, "ADF statistic": stat, "p-value": p, "Stationary at 5%": bool(p < .05)})
        except Exception:
            rows.append({"Series": c, "ADF statistic": np.nan, "p-value": np.nan, "Stationary at 5%": None})
    return pd.DataFrame(rows)


def run_ardl(df, ycol, xcols, max_p=2, max_q=2, ic="aic"):
    xcols = list(xcols)
    if not xcols:
        raise ValueError("Select at least one exogenous variable.")
    if ycol in xcols:
        raise ValueError("The dependent variable cannot also be an exogenous variable.")
    raw = df[[ycol] + xcols].apply(pd.to_numeric, errors="coerce")
    data = raw.dropna().reset_index(drop=True)
    if len(data) < 25:
        raise ValueError("ARDL needs more complete time observations; at least 25 are recommended.")

    selected = ardl_select_order(data[ycol], maxlag=max_p, exog=data[xcols], maxorder=max_q,
                                 ic=ic, trend="c", glob=False)
    res = selected.model.fit()
    params = res.params

    ar_lags = _lags(params, ycol)
    alpha = float(sum(params[f"{ycol}.L{k}"] for k in ar_lags))
    den = 1 - alpha

    rows, terms = [], [f"{ycol}: lags {ar_lags[0]}–{ar_lags[-1]}" if ar_lags else f"{ycol}: no lags"]
    for x in xcols:
        lags = _lags(params, x)
        if not lags:
            rows.append({"Variable": x, "Sum of distributed-lag coefficients": np.nan, "Sum of AR coefficients": alpha,
                         "Long-run multiplier": np.nan, "Comment": "Dropped by lag selection"})
            continue
        beta = float(sum(params[f"{x}.L{k}"] for k in lags))
        if abs(den) <= 1e-8 or alpha >= 1:
            lr, comment = np.nan, "AR coefficients sum to ≥ 1 (unit root/explosive): multiplier undefined"
        else:
            lr, comment = beta / den, ""
        rows.append({"Variable": x, "Sum of distributed-lag coefficients": beta, "Sum of AR coefficients": alpha,
                     "Long-run multiplier": lr, "Comment": comment})
        terms.append(f"{x}: lags {lags[0]}–{lags[-1]}")

    return {
        "summary": res.summary().as_text(),
        "model_order": "; ".join(terms),
        "long_run": pd.DataFrame(rows),
        "adf": _adf_table(data),
        "aic": float(res.aic), "bic": float(res.bic), "nobs": int(res.nobs),
        "dropped_rows": int(len(raw) - len(data)),
    }

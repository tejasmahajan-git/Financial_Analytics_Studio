"""Long-only portfolio optimisation and historical risk statistics."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _clean(w):
    w = np.clip(w, 0, 1)
    return w / w.sum()


def run_portfolio(returns, periods=252, rf=0.0, n_frontier=40):
    """`returns`: periodic decimal returns (0.01 = 1%), one column per asset.
    `periods`: periods per year; `rf`: annual risk-free rate."""
    r = returns.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if r.shape[1] < 2 or len(r) < 30:
        raise ValueError("Select at least two assets and provide at least 30 complete return observations.")
    if (r.abs() > 1).any().any():
        raise ValueError("Values appear larger than 100%; confirm inputs are decimal returns, not prices or percentages.")

    mu = r.mean().values * periods          # annualised arithmetic mean
    cov = r.cov().values * periods
    n = len(mu)

    def stats(w):
        ret = float(w @ mu)
        vol = float(np.sqrt(max(w @ cov @ w, 0)))
        return ret, vol, (ret - rf) / vol if vol > 0 else np.nan

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
    bounds = [(0, 1)] * n
    x0 = np.ones(n) / n
    minres = minimize(lambda w: stats(w)[1], x0, bounds=bounds, constraints=cons, method="SLSQP")
    maxres = minimize(lambda w: -stats(w)[2], x0, bounds=bounds, constraints=cons, method="SLSQP")
    if not minres.success or not maxres.success:
        raise ValueError("Portfolio optimiser did not converge. Check the return series for constant or highly collinear assets.")
    wmin, wmax = _clean(minres.x), _clean(maxres.x)

    weights = pd.DataFrame({"Asset": r.columns, "Minimum Variance Weight": wmin, "Maximum Sharpe Weight": wmax})

    summary = pd.DataFrame(
        [(name, *stats(w)) for name, w in [("Minimum variance", wmin), ("Maximum Sharpe", wmax), ("Equal weight", x0)]],
        columns=["Portfolio", "Annualised return", "Annualised volatility", "Sharpe ratio"])

    frontier = []
    for target in np.linspace(float(mu.min()), float(mu.max()), n_frontier):
        res = minimize(lambda w: stats(w)[1], x0, bounds=bounds, method="SLSQP",
                       constraints=[*cons, {"type": "eq", "fun": lambda w, t=target: w @ mu - t}])
        if res.success:
            ret, vol, sh = stats(res.x)
            frontier.append({"Return": ret, "Volatility": vol, "Sharpe": sh})

    cumulative = (1 + r).cumprod() - 1
    var = r.quantile(.05)
    cvar = r.where(r.le(var)).mean()
    risk = pd.DataFrame({
        "Mean return per period": r.mean(), "Volatility per period": r.std(),
        "Annualised return": r.mean() * periods, "Annualised volatility": r.std() * np.sqrt(periods),
        "Historical VaR 95%": var, "Historical CVaR 95%": cvar,
        "Skewness": r.skew(), "Excess kurtosis": r.kurt()})

    return {"weights": weights, "summary": summary, "frontier": pd.DataFrame(frontier), "cumulative": cumulative,
            "risk": risk, "max_sharpe": stats(wmax)[2], "min_volatility": stats(wmin)[1], "n_obs": len(r)}

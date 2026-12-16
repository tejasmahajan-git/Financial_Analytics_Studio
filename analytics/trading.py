"""Long-only moving-average + RSI strategy and a simple historical backtest."""
import numpy as np
import pandas as pd


def run_trading(df, date_col, price_col, short=20, long=50, fee=.001, rsi_cap=70):
    """Enter when the short MA is above the long MA and RSI(14) < rsi_cap; stay in while the
    short MA remains above the long MA; exit when the trend turns down. Signals are lagged one
    period (trade on the next return) and each unit of turnover costs `fee`."""
    if short >= long:
        raise ValueError("The short moving average window must be smaller than the long window.")
    d = df[[date_col, price_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[price_col] = pd.to_numeric(d[price_col], errors="coerce")
    d = d.dropna().sort_values(date_col).drop_duplicates(date_col).reset_index(drop=True)
    if len(d) < long + 20:
        raise ValueError(f"Need at least {long + 20} valid prices for the selected long moving average.")
    if (d[price_col] <= 0).any():
        raise ValueError("Prices must be positive.")

    px = d[price_col]
    d["Short MA"], d["Long MA"] = px.rolling(short).mean(), px.rolling(long).mean()
    delta = px.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    bullish = (d["Short MA"] > d["Long MA"]).to_numpy()
    can_enter = (d["RSI"] < rsi_cap).to_numpy()
    signal, pos = [], 0
    for up, ok in zip(bullish, can_enter):
        if not up:
            pos = 0
        elif pos == 0 and ok:
            pos = 1
        signal.append(pos)
    d["Signal"] = signal

    d["Market Return"] = px.pct_change().fillna(0)
    d["Position"] = d["Signal"].shift(1).fillna(0)
    d["Turnover"] = d["Position"].diff().abs().fillna(d["Position"].abs())
    d["Strategy Return"] = d["Position"] * d["Market Return"] - d["Turnover"] * fee
    d["Strategy Equity"] = (1 + d["Strategy Return"]).cumprod()
    d["BuyHold Equity"] = (1 + d["Market Return"]).cumprod()
    drawdown = d["Strategy Equity"] / d["Strategy Equity"].cummax() - 1

    equity = d[[date_col, "Strategy Equity", "BuyHold Equity"]].rename(
        columns={date_col: "Date", "Strategy Equity": "Strategy", "BuyHold Equity": "Buy & Hold"})
    indicators = d[[date_col, "RSI", "Short MA", "Long MA"]].rename(columns={date_col: "Date"})

    # A signal change on day t is executed at day t's close and earns from day t+1 (hence the lag above).
    change = d["Signal"].diff().fillna(d["Signal"])
    change.iloc[-1] = 0  # a change on the last bar can never be traded
    trades = pd.DataFrame({"Date": d.loc[change != 0, date_col], "Price": px[change != 0],
                           "Action": np.where(change[change != 0] > 0, "Buy", "Sell")}).reset_index(drop=True)

    return {"equity": equity, "indicators": indicators, "trades": trades,
            "total_return": float(d["Strategy Equity"].iloc[-1] - 1),
            "buy_hold": float(d["BuyHold Equity"].iloc[-1] - 1),
            "max_drawdown": float(drawdown.min()),
            "n_trades": int((trades["Action"] == "Buy").sum()),
            "exposure": float(d["Position"].mean())}

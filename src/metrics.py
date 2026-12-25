"""Measure one run: cumulative return, Sharpe, drawdown, and one summary row"""

import numpy as np

def cumulative_return(equity):
    return equity.iloc[-1] - 1


def daily_returns(equity):
    daily = equity.resample("1D").last()        #each day's last equity value
    prev = daily.shift(1, fill_value = 1)
    return daily/prev - 1


def sharpe(daily_ret):
    std = daily_ret.std()
    if std == 0:
        return np.nan                           #flat equity: no risk, so Sharpe undefined
    return daily_ret.mean() / std * np.sqrt(365)


def drawdown(equity):
    peak = equity.cummax().clip(lower = 1)      #max until that time
    return equity/peak - 1

def max_drawdown(equity):
    daily = equity.resample("1D").last()
    return drawdown(daily).min()

def summarize(result):
    """One row for one engine"""
    entries = (result["turnover"] == 1) & (result["position"] == 1)
    return {
        "cum_gross": cumulative_return(result["equity_gross"]),
        "cum_net": cumulative_return(result["equity_net"]),
        "sharpe_gross": sharpe(daily_returns(result["equity_gross"])),
        "sharpe_net": sharpe(daily_returns(result["equity_net"])),
        "max_dd_net": max_drawdown(result["equity_net"]),
        "buys_sells": int(result["turnover"].sum()),
        "round_trips": int(entries.sum()),
        "time_invested": result["position"].mean(),
    }
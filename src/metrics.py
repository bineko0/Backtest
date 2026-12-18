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


def max_drawdown(equity):
    daily = equity.resample("1D").last()
    peak = daily.cummax().clip(lower = 1)       #highest value so far, never below 1
    return (daily/peak - 1).min()
"""Run models on one chunk with exit cost, and combine them by weight"""
import pandas as pd

from engine import run_backtest
from metrics import daily_returns


def close_out(result, cost_rate):
    """If the model still long on last bar of this chunk, pay one exit cost here"""
    result = result.copy()
    if result["position"].iloc[-1] == 1:
        result.loc[result.index[-1], "net"] -= cost_rate
        result["equity_net"] = (1 + result["net"]).cumprod()        # recompute
    return result


def run_on_chunk(strategy, prices, start, end, cost_rate):
    """Run one model on one chunk alone, starting flat, with exit cost at the end"""
    signal = strategy.generate_signals(prices)
    result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
    return close_out(result, cost_rate)


def daily_net_returns(strategy, prices, start, end, cost_rate):
    """Daily net returns of one model on one chunk, exit cost included"""
    return daily_returns(run_on_chunk(strategy, prices, start, end, cost_rate)["equity_net"])


def combine(results, weights):
    """Combine results from set of models into only one final result"""
    set_ = pd.DataFrame({col: sum(w * r[col] for w, r in zip(weights, results))                     # = sum of the whole set
                         for col in ["equity_gross", "equity_net", "position", "turnover"]})
    
    #   set_:        equity_gross  equity_net  position  turnover
    #   bar 1             1.000       1.000       0.0       0.0
    #   bar 2             1.000       1.000       0.5       0.5
    #   bar 3             1.050       1.050       0.5       0.0
    #   bar 4             1.105       1.105       0.5       0.0

    for kind in ["gross", "net"]:
        equity = set_[f"equity_{kind}"]
        set_[kind] = equity / equity.shift(1, fill_value=1) - 1      # calculate returns
    return set_

    #   set_:        equity_gross  equity_net  position  turnover   gross     net
    #   bar 1             1.000       1.000       0.0       0.0    0.0000  0.0000
    #   bar 2             1.000       1.000       0.5       0.5    0.0000  0.0000
    #   bar 3             1.050       1.050       0.5       0.0    0.0500  0.0500
    #   bar 4             1.105       1.105       0.5       0.0    0.0524  0.0524

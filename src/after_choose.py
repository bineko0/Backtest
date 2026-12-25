import pandas as pd

from engine import run_backtest

def close_out(result, cost_rate):
    """If the model still long on last bar of this chunk, pay one exit cost here"""
    result = result.copy()
    if result["position"].iloc[-1] == 1:
        result.loc[result.index[-1], "net"] -= cost_rate
        result["equity_net"] = (1 + result["net"]).cumprod()        # recompute
    return result


def run_chosen_models(strategies, prices, start, end, cost_rate):
    """Adjust chosen model with close cost at the end of chunk"""
    results = []
    for strategy in strategies:
        signal = strategy.generate_signals(prices)
        result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
        results.append(close_out(result, cost_rate))
    return results


def set_weights(corr, min_avg_corr):
    """Weight each model by 1/its avg correlation with others, summing to 1"""
    n = len(corr)                                       # number of rows
    avg = (corr.sum() - 1) / (n-1)                      # avg of each column
    raw = 1 / avg.clip(lower = min_avg_corr)           
    return raw / raw.sum()                              # normalize raw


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


def passes_oos(is_sharpe, oos_sharpe, min_sharpe, min_ratio):
    """Check a set prevent decay"""
    return is_sharpe > 0 and oos_sharpe > min_sharpe and oos_sharpe >= min_ratio*is_sharpe
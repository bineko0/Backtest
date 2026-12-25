"""Turn a signal into position, returns, equity and the list of trades"""

import numpy as np
import pandas as pd


TRADE_COLUMNS = ["entry_time", "entry_price", "exit_time", "exit_price",
                 "gross_return", "net_return", "bars_held", "status"]


def run_backtest(prices, signal, cost_rate, shift = 1):
    """Turn a signal into position, returns and equity, bar by bar"""
    # Bar     Open    Close   Position    Signal          Gross       Net
    #                         (at open)   (aft close)
    # 1       100     100     0           0               0%          
    # 2       100     105     0           1               0%
    # 3       100     110     1           1               +10%        +9.9%
    # 4       110     99      1           0               -10%        -10%
    # 5       108.9   100     0           0               +10%        +9.9%
    
    open_ = prices["Open"]
    close = prices["Close"]

    position = signal.shift(shift).fillna(0)                    # [0, 0, 1, 1, 0]

    prev_position = position.shift(1).fillna(0)                 # [0, 0, 0, 1, 1]
    gap_return = (open_ /close.shift(1) - 1).fillna(0)          # [0, 0, -4.76%, 0, +10%] 
    bar_return = close / open_ -1                               # [0, +5%, +10%, -10%, -8.17%]      
    gross = (1 + prev_position * gap_return) * (1 + position * bar_return) - 1                          # [0, 0, +10%, -10%, +10%]
    """own gap_return when previous own it"""                            
    """own bar_return when current own it"""
    
    turnover = position.diff().fillna(position).abs()           # [0, 0, 1, 0, 1] => 2 trades

    net = gross - turnover * cost_rate                          # [0, 0, 0.099, -0.10, 0.099]

    return pd.DataFrame({
        "signal": signal,
        "position": position,
        "gross": gross,
        "turnover": turnover,
        "net": net,
        "equity_gross": (1 + gross).cumprod(),                  # [1, 1, 1.1, 0.99, 1.089]
        "equity_net": (1 + net).cumprod(),                      # [1, 1, 1.099, 0.9891, 1.0870209]
    })


def extract_trades(prices, result):
    """One row per trade, built from the engine's output"""
    position = result["position"]                               # A: [0,0,1,1,0]    B: [0,0,1,1,1]
    turnover = result["turnover"]                               # A: [0,0,1,0,1]    B: [0,0,1,0,0]

    entries = np.flatnonzero((turnover == 1) & (position == 1)) # A: [2]    B: [2]  here index ~ array
    exits = np.flatnonzero((turnover == 1) & (position == 0))   # A: [4]    B: []

    trades = []

    # Above, we just know lists of entries + exists. Now, we match each entry with their exit.
    for (i, entry) in enumerate(entries):       # O(n): #entries (not too many) << #position e.x. (0,2)
        closed = (i < len(exits))               # i = 0, entry = 2 (A and B). Here i ~ index of exit
        if closed:      
            exit_ = exits[i]
            end = exit_                         # A: end = exist[0] = 4
        else:
            end = len(result) - 1               # B: end = 5 - 1 = 4

        # Before, there is gross, net for each bar, not for each purchase
        gross = (1 + result["gross"].iloc[entry:end + 1]).prod() - 1    # A: 1.1 x 0.9 x 1.1 - 1 = +8.9%        B: 1.1 x 0.9 x 1.0101 - 1 = 0%
        net = (1 + result["net"].iloc[entry:end +1]).prod() - 1         # A: 1.099 x 0.9 x 1.099 - 1 = +8.7%    B: -0.0909%
        # Here calculate indirectly because costs are given in %, depend on state

        trades.append({
            "entry_time": prices.index[entry],                                     # 02:00
            "entry_price": prices["Open"].iloc[entry],                             # 100
            "exit_time": prices.index[exit_] if closed else pd.NaT,                # A: 04:00   B: NaT
            "exit_price": prices["Open"].iloc[exit_] if closed else np.nan,        # A: 108.9   B: NaN
            "gross_return": gross,
            "net_return": net,
            "bars_held": end - entry if closed else end - entry + 1,               # A: 4−2 = 2   B: 4−2+1 = 3
            "status": "closed" if closed else "open",
        })

    return pd.DataFrame(trades, columns=TRADE_COLUMNS)



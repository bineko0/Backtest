import pandas as pd 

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
    gross = (1 + prev_position * gap_return) * (1 + position * bar_return) - 1  
    #own gap_return when prev own it                            # [0, 0, +10%, -10%, +10%]
    #own bar_return when current own it
    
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
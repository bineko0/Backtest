"""Rolling optimization (walk-forward)

    chunks = make_chunks(prices.index, 10000)     # [(first time, last time), ...] count backward
    rounds = make_rounds(len(chunks))             # [{"round": 1, "is": 1, "oos": 2, "live": 3}, ...]
    rows = run_model_chunks(strategy, prices, chunks, cost_rate, n_blocks = 4)      # one row per chunk
"""
import numpy as np

from engine import run_backtest
from metrics import daily_returns, sharpe, summarize

def make_chunks(index, size):
    n = len(index) // size              # number of full chunks         23 // 5 = 4
    first = len(index) - n * size       # index of first used bar       23 - 20 = 3
    return [(index[first + k*size], index[first + (k+1)*size -1]) for k in range(n)]        # [(3,7),(8,12),(13,17)(18,22)]


def make_rounds(n_chunks):                  
    return [{"round": k, "is": k, "oos": k+1, "live": k+2} for k in range(1, n_chunks-1)]   # for n_chunks = 5 => 3 rounds


def run_model_chunks(strategy, prices, chunks, cost_rate, n_blocks):
    """Signal is computed once on full history, then the engine runs on each chunk alone, starting flat.
    If model is already long when a chunk starts, the chunk buys at its second bar and pays the cost."""
    
    signal = strategy.generate_signals(prices)
    rows = []

    for chunk, (start, end) in enumerate(chunks, start=1):
        result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
        row = {**vars(strategy), "chunk": chunk, **summarize(result)}
        daily = daily_returns(result["equity_net"])
        
        for b, days in enumerate(np.array_split(np.arange(len(daily)), n_blocks), start=1):
            row[f"sharpe_net_b{b}"] = sharpe(daily.iloc[days])
        
        rows.append(row)

    return rows

    # run for one model SMA(19.49)
    # [
    #     {'fast': 19, 'slow': 49, 'chunk': 1,
    #     'cum_gross': 1.709, 'cum_net': 0.831, 'sharpe_gross': 1.86, 'sharpe_net': 1.229,
    #     'max_dd_net': -0.446, 'buys_sells': 261, 'round_trips': 131, 'time_invested': 0.525,
    #     'sharpe_net_b1': 2.116, 'sharpe_net_b2': 0.668, 'sharpe_net_b3': -1.305, 'sharpe_net_b4': 2.214},

    #     {'fast': 19, 'slow': 49, 'chunk': 2,
    #     'cum_gross': 1.046, 'cum_net': 0.431, 'sharpe_gross': 1.473, 'sharpe_net': 0.861,
    #     'max_dd_net': -0.448, 'buys_sells': 238, 'round_trips': 119, 'time_invested': 0.579,
    #     'sharpe_net_b1': -1.491, 'sharpe_net_b2': 4.915, 'sharpe_net_b3': 1.258, 'sharpe_net_b4': -2.002},

    #     {... 'chunk': 3 ...},
    #     {... 'chunk': 4 ...},
    #     {... 'chunk': 5 ...},
    # ]
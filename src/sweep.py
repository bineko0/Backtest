from concurrent.futures import ProcessPoolExecutor
from itertools import product

from engine import run_backtest
from metrics import summarize
from strategies import RSIStrategy, SMACrossover

def expand_range(first, last, step):
    """[2,100,1] -> 2, 3,, ..., 100 (last value included)"""
    return range(first, last + 1, step) 


def run_model(strategy, prices, start, end, cost_rate):
    signal = strategy.generate_signals(prices)
    result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
    return {**vars(strategy),**summarize(result)}


def drop_rare_models(table, min_round_trips):
    enough = table["round_trips"] >= min_round_trips
    return table.assign(sharpe_net=table["sharpe_net"].where(enough))       # keep if round_trips >= 15, else NaN


def to_matrix(table, row, column):
    return table.pivot(index=row, columns=column, values="sharpe_net")      # turn into matrix


def make_sma_models(fasts, slows):                                          
    return [SMACrossover(fast, slow) for fast, slow in product(fasts, slows) if fast < slow]


def make_rsi_models(periods, buy_belows, sell_aboves):
    return [RSIStrategy(period, buy_below, sell_above)
            for period, buy_below, sell_above in product(periods, buy_belows, sell_aboves)]


def run_parallel(job, models, n_jobs):                              # 18 graders for 14 751 papers
    """job(model) for every model, on n_jobs processes; results in the same order as models

    Two Windows rules:
    - Windows starts each process as a fresh Python that imports main.py again, so the pool
      must only start from code under `if __name__ == "__main__":`
    - job must be a function defined at the top of a module (like run_model, or a partial of it).
      A lambda or a function defined inside another function can't be sent to another process"""
    
    if n_jobs == 1:                                                 # 1 grader => run 1 core
        return [job(model) for model in models]                     
    chunksize = max(1, len(models) // (n_jobs*4))                   # stack of 204 papers => 72 stacks
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:           # pool = set of 18 graders
        return list(pool.map(job, models, chunksize=chunksize))     # wait then combine to original list
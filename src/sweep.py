"""run every model of one matrix through the engine, for one timeframe"""
from itertools import product

import pandas as pd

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


def run_sma_sweep(prices, fasts, slows, start, end, cost_rate):
    """Every valid (fast, slow) pair"""
    rows = []
    for fast, slow in product(fasts, slows):
        if fast >= slow:
            continue
        strategy = SMACrossover(fast,slow)
        rows.append(run_model(strategy, prices, start, end, cost_rate))
    return pd.DataFrame(rows)


def run_rsi_sweep(prices, periods, buy_belows, sell_aboves, start, end, cost_rate):
    """Every (period, buy_below, sell_above) combination"""
    rows = []
    for (period, buy_below, sell_above) in product(periods, buy_belows, sell_aboves):
        strategy = RSIStrategy(period, buy_below, sell_above)
        rows.append(run_model(strategy, prices, start, end, cost_rate))
    return pd.DataFrame(rows)


def drop_rare_models(table, min_round_trips):
    enough = table["round_trips"] >= min_round_trips
    return table.assign(sharpe_net=table["sharpe_net"].where(enough))       # keep if round_trips >= 15, else NaN


def to_matrix(table, row, column):
    return table.pivot(index=row, columns=column, values="sharpe_net")      # turn into matrix

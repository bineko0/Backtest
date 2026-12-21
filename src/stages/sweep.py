import time

from data_loader import load_prices
from costs import CostModel
from sweep import expand_range, run_rsi_sweep, run_sma_sweep
from save import save_sweep


def run(cfg):
    #1: Set up
    start, end = cfg["periods"]["train"]
    cost_rate = CostModel(**cfg["costs"]).rate

    #2: SMA, one matrix per timeframe
    sma = cfg["sweep"]["sma"]                   
    fasts = expand_range(*sma["fast"])          # expand_range([2, 100, 1])
    slows = expand_range(*sma["slow"])          # expand_range([3, 200, 1])

    
    for data_frequency in sma["data_frequency"]:
        print(f"SMA {data_frequency}: running...")
        began = time.perf_counter()
        
        data_cfg = {**cfg["data"], "data_frequency": data_frequency}        # {datacfg, data_frequency: 1h}
        prices = load_prices(**data_cfg)
        
        table = run_sma_sweep(prices, fasts, slows, start, end, cost_rate)
        path = save_sweep(table, f"sma_{data_frequency}")
        
        print(f"  {len(table)} models in {time.perf_counter() - began:.0f}s, saved {path}")


    #3: RSI, one matrix per timeframe
    rsi = cfg["sweep"]["rsi"]
    periods = expand_range(*rsi["period"])
    buy_belows = expand_range(*rsi["buy_below"])
    sell_aboves = expand_range(*rsi["sell_above"])

    for data_frequency in rsi["data_frequency"]:
        print(f"RSI {data_frequency}: running...")
        began = time.perf_counter()

        data_cfg = {**cfg["data"], "data_frequency": data_frequency}
        prices = load_prices(**data_cfg)

        table = run_rsi_sweep(prices, periods, buy_belows, sell_aboves, start, end, cost_rate)
        path = save_sweep(table, f"rsi_{data_frequency}")

        print(f"  {len(table)} models in {time.perf_counter() - began:.0f}s, saved {path}")

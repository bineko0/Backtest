import time
from functools import partial

import pandas as pd

from data_loader import load_prices
from costs import CostModel
from sweep import expand_range, make_rsi_models, make_sma_models, run_model, run_parallel
from save import save_sweep


def run(cfg):
    #1: Set up
    start, end = cfg["periods"]["train"]
    cost_rate = CostModel(**cfg["costs"]).rate
    sweep = cfg["sweep"]
    n_jobs = sweep["n_jobs"]

    #2: Two matrices, as lists of strategy objects
    sma, rsi = sweep["sma"], sweep["rsi"]                  
    sma_models = make_sma_models(expand_range(*sma["fast"]), expand_range(*sma["slow"]))
    rsi_models = make_rsi_models(expand_range(*rsi["period"]),
                                 expand_range(*rsi["buy_below"]),
                                 expand_range(*rsi["sell_above"]))

    #3: Each matrix on each of its timeframes
    for name, models, frequencies in [("sma", sma_models, sma["data_frequency"]),
                                      ("rsi", rsi_models, rsi["data_frequency"])]:
        for data_frequency in frequencies:
            print(f"{name} {data_frequency}: running {len(models)} models on {n_jobs} processes...")
            began = time.perf_counter()

            prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})                       # prices(1h)

            job = partial(run_model, prices=prices, start=start, end=end, cost_rate=cost_rate)              # job(x) = run_model(x, prices=prices, start=start, end=end, cost_rate=cost_rate)
            table = pd.DataFrame(run_parallel(job, models, n_jobs))                                         # one table for 1h: 14 751 lines
            path = save_sweep(table, f"{name}_{data_frequency}")

            print(f"  {len(table)} models in {time.perf_counter() - began:.0f}s, saved {path}")



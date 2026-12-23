"""Stage: every model on every chunk, for each timeframe of the walk-forward"""
import time
from functools import partial

import pandas as pd

from costs import CostModel
from data_loader import load_prices
from rolling import make_chunks, run_model_chunks
from save import save_rolling_csv
from sweep import expand_range, make_rsi_models, make_sma_models, run_parallel


def run(cfg):
    #1: Set up
    rolling = cfg["rolling"]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    sweep = cfg["sweep"]
    n_jobs = sweep["n_jobs"]

    #2: Two matrics as list of all params
    sma, rsi = sweep["sma"], sweep["rsi"]

    matrices = {
        "sma": make_sma_models(expand_range(*sma["fast"]), expand_range(*sma["slow"])),
        "rsi": make_rsi_models(expand_range(*rsi["period"]),
                               expand_range(*rsi["buy_below"]),
                               expand_range(*rsi["sell_above"])),
    }

    #3: Each timeframe: its chunks (22 chunks, 11 chunks, 5 chunks), then >> models on every chunk
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})       # full history
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])        # make_chunks(2018->2024, size = 10000) return [(,) (,)...]
        job = partial(run_model_chunks, prices=prices, chunks=chunks,                   # job = run one model through all chunks
                      cost_rate=cost_rate, n_blocks=rolling["n_blocks"])

        for name, models in matrices.items():                                           # only 2 items      sma: list of sma    &   rsi: list of rsi
            print(f"{name} {data_frequency}: {len(models)} models x {len(chunks)} chunks on {n_jobs} processes...")
            began = time.perf_counter()

            results = run_parallel(job, models, n_jobs)                                 # run job through all models
            table = pd.DataFrame([row for rows in results for row in rows])             # flatten into one table

            path = save_rolling_csv(table, f"{name}_{data_frequency}")
            print(f"  {len(table)} rows in {time.perf_counter() - began:.0f}s, saved {path}")

            # table with first rows of sma_1h

            #     fast  slow  chunk  cum_net  sharpe_net  round_trips  sharpe_net_b1   b2      b3      b4
            # 0     2     3      1    -1.00       -9.75         2047          -8.62  -12.34  -13.19   -7.63
            # 1     2     3      2    -1.00       -8.35         1922         -17.12   -9.08   -5.34   -8.26
            # 2     2     3      3    -1.00      -12.92         2000         -11.95  -14.92  -12.25  -12.88
            # 3     2     3      4    -1.00      -14.24         2030         -16.56   -9.01  -18.69  -16.36
            # 4     2     3      5    -1.00      -12.06         1964         -11.78  -10.28  -14.98  -11.75
            # 5     2     4      1    -0.99       -6.48         1481          -6.25   -9.96   -7.40   -4.12
            # 6     2     4      2    -0.98       -5.71         1411         -11.97   -4.86   -3.22   -6.74
            # ...
            # 73754 199  200     5     ...
            
            # total = 5 chunk x 14 751 params = 73755 rows
        
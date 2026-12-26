"""Stage: live portfolio of every round, chosen on its OOS chunk"""
import time

import pandas as pd

from costs import CostModel
from data_loader import load_prices
from pairs import make_portfolio
from rolling import make_chunks, make_rounds
from save import load_members, load_rolling_rows, save_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]                  # names = ["sma", "rsi"]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate

    #2: For each data_frequency
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})       # full history
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        rounds = make_rounds(len(chunks))

        #3: For each strategy
        for name in names:
            walk = f"{name}_{data_frequency}"
            members = load_members(f"oos_{walk}")
            clusters = load_rolling_rows(f"oos_clusters_{walk}")
            if not set(clusters["round"]) <= {round_["round"] for round_ in rounds}:
                raise ValueError(f"{walk}: the OOS files have rounds these chunks don't, rerun from rolling_is")
            print(f"{walk}: {len(rounds)} rounds...")
            began = time.perf_counter()

            #4: For each round
            portfolios, n_models = [], []
            for round_ in rounds:
                oos_start, oos_end = chunks[round_["oos"]-1]
                portfolio = make_portfolio(members[members["round"] == round_["round"]],
                                           clusters[clusters["round"] == round_["round"]],
                                           prices, oos_start, oos_end, STRATEGIES[name],
                                           list(sweep[name]), cost_rate, sweep["n_jobs"])
                portfolios.append(portfolio.assign(round=round_["round"]))
                n_models.append(len(portfolio))

            #5: Save
            path = save_rolling_rows(pd.concat(portfolios), f"portfolio_{walk}")
            print(f"  models per round (0 = cash): {n_models}")
            print(f"  done in {time.perf_counter() - began:.0f}s, saved {path}")
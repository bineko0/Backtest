"""Stages: OOS of every round: split each chosen cluster again and keep the sub-clusters that held up"""
import time

import pandas as pd

from out_of_sample import oos_round
from rolling import make_rounds
from save import load_members, load_rolling_csv, save_members, save_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]                  # names = ["sma", "rsi"]

    #2: For each data_frequency
    for data_frequency in rolling["data_frequency"]:
        min_round_trips = rolling["min_round_trips"][data_frequency]

        #3: For each strategy
        for name in names:
            walk = f"{name}_{data_frequency}"
            table = load_rolling_csv(walk)
            is_members = load_members(f"is_{walk}")
            rounds = make_rounds(table["chunk"].max())
            print(f"{walk}: {len(rounds)} rounds...")
            began = time.perf_counter()

            #4: For each round, its IS members and only rows of its OOS chunk
            all_members, all_subclusters, n_won = [], [], []
            for round_ in rounds:
                round_members = is_members[is_members["round"] == round_["round"]]
                oos_rows = table[table["chunk"] == round_["oos"]]
                members, clusters = oos_round(round_members, oos_rows, sweep[name], min_round_trips, rolling)
                all_members.append(members.assign(round=round_["round"]))
                all_subclusters.append(clusters.assign(round=round_["round"]))
                n_won.append(int(clusters["won"].sum()))

             #5: Save
            save_members(pd.concat(all_members), f"oos_{walk}")
            path = save_rolling_rows(pd.concat(all_subclusters), f"oos_clusters_{walk}")
            print(f"  winning clusters per round: {n_won}")
            print(f"  done in {time.perf_counter() - began:.0f}s, saved {path}")
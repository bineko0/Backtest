"""Stage: IS of every round: cluster x on y_IS and choose up to 5 clusters"""
import time 

import pandas as pd

from in_sample import choose_clusters
from rolling import make_rounds
from save import load_rolling_csv, save_members, save_rolling_rows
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
            rounds = make_rounds(table["chunk"].max())
            print(f"{walk}: {len(rounds)} rounds...")
            began =  time.perf_counter()

            #4: For each round, only rows of its IS chunk
            all_members, all_clusters = [], []
            for round_ in rounds:
                is_rows = table[table["chunk"] == round_["is"]]             # check table[chunk = 1,..]
                k, members, clusters = choose_clusters(is_rows, sweep[name], min_round_trips, rolling)

                all_members.append(members.assign(round=round_["round"], k=k))
                all_clusters.append(clusters.assign(round=round_["round"], k=k))

            #5: Save
            members, clusters = pd.concat(all_members), pd.concat(all_clusters)
            save_members(members, f"is_{walk}")
            path = save_rolling_rows(clusters, f"is_clusters_{walk}")
            n_chosen = members.loc[members["chosen"], "round"].nunique()
            print(f"  {n_chosen} of {len(rounds)} rounds with a chosen cluster in "
                  f"{time.perf_counter() - began:.0f}s, saved {path}")
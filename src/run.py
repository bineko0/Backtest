import pandas as pd

from after_choose import combine, passes_oos, run_chosen_models, set_weights
from choose import choose_cluster, pick_set
from metrics import daily_returns, sharpe

def run_round(table, round_, chunks, prices, model_class, ranges, cost_rate, settings, min_round_trips):
    """Run one round: choose a weighted set on IS, check it on OOS"""
    
    row = {"round": round_["round"]}
    for name in ["is", "oos", "live"]:
        row[f"{name}_start"], row[f"{name}_end"] = chunks[round_[name] -1]

    #1: Cluster, Set
    is_rows = table[table["chunk"] == round_["is"]]                                                                 # return one chunk's slice of table
    cluster, info = choose_cluster(is_rows, ranges, min_round_trips, settings["top_share"], settings["k_range"],    # return best cluster
                                   settings["ps_threshold"], settings["ps_splits"], settings["min_cluster_size"])
    
    row.update(info)
    if cluster is None:
        return {**row, "passed": False}, []

    picked = pick_set(cluster, ranges, settings["n_models"])                                        # return set = ~5 models from chosen cluster
    models = [model_class(**{p: int(r[p]) for p in ranges}) for _, r in picked.iterrows()]          # [SMACrossover(..,..), SMACrossover(..,..)]

    #2: Adjust
    is_results = run_chosen_models(models, prices, row["is_start"], row["is_end"], cost_rate)       # run set with adjusted close costs on IS             
    
    corr = pd.concat([daily_returns(r["equity_net"]) for r in is_results], axis=1, keys=picked.index).corr()        # calculate corr between ~5 models
    weights = set_weights(corr, settings["min_avg_corr"])                                           # set weight

    #3: Decay check
    oos_results = run_chosen_models(models, prices, row["oos_start"], row["oos_end"], cost_rate)    # run set with adjusted on OOS
    
    is_sharpe = sharpe(daily_returns(combine(is_results, weights)["equity_net"]))
    oos_sharpe = sharpe(daily_returns(combine(oos_results, weights)["equity_net"]))
    
    passed = passes_oos(is_sharpe, oos_sharpe, settings["oos_min_sharpe"], settings["oos_min_ratio"])
    
    row.update({"is_sharpe": is_sharpe, "oos_sharpe": oos_sharpe,
                "oos_is_ratio": oos_sharpe / is_sharpe, "passed": bool(passed)})

    set_rows = picked[list(ranges)].assign(round=round_["round"], is_sharpe=picked["sharpe_net"], weight=weights)
    #     fast  slow  round  is_sharpe    weight
    # 96      6    10      1   2.782991  0.339371
    # 105     6    13      1   3.316922  0.328116
    # 114     6    16      1   3.519772  0.332513
    
    return row, set_rows.to_dict("records")

    # row = {
    #     # 1. which chunks this round uses (lines 11-13)
    #     "round": 1,
    #     "is_start":   Timestamp("2020-01-01"), "is_end":   Timestamp("2021-02-03"),
    #     "oos_start":  Timestamp("2021-02-04"), "oos_end":  Timestamp("2022-03-10"),
    #     "live_start": Timestamp("2022-03-11"), "live_end": Timestamp("2023-04-14"),

    #     # 2. the chosen cluster, from choose_cluster's info (row.update(info))
    #     "k": 2,
    #     "size": 24.0,
    #     "mean": 3.3152,
    #     "std_space": 0.2856,
    #     "std_time": 1.7282,
    #     "worst_block": 1.9411,
    #     "score": 1.3015,              # 3.3152 − 0.2856 − 1.7282

    #     # 3. the set on IS and OOS, and the decay check (lines 40-41)
    #     "is_sharpe": 3.2859,          # the whole set (3 models with their weights) on IS
    #     "oos_sharpe": 4.4723,         # the same set, same weights, on OOS
    #     "oos_is_ratio": 1.3611,       # 4.4723 / 3.2859
    #     "passed": True,               # 3.29 > 0 ✔, 4.47 > 0 ✔, 4.47 ≥ 0.5 × 3.29 = 1.64 ✔
    # }
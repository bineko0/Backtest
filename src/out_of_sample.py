"""OOS: split each chosen cluster again on its OOS Sharpe, and keep the sub-clusters that held up"""
import numpy as np
import pandas as pd

from clustering import cluster_points, find_clusters, sharpe_bounds, usable_models

MEMBER_COLUMNS = ["is_sharpe", "oos_sharpe", "sub", "parent"]
CLUSTER_COLUMNS = ["sub", "size", "median_is", "median_oos", "drop", "won", "parent","k", "whole"]


def split_on_oos(members, oos_rows, ranges, min_round_trips, rolling):                  # members from a chosen cluster
    """Split one chosen cluster on OOS: k, whether it stays whole, and its models with their sub-cluster"""
    usable = usable_models(oos_rows, min_round_trips)
    low, high = sharpe_bounds(usable["sharpe_net"], rolling["sharpe_scale"])       

    oos = usable[[*ranges, "sharpe_net"]].rename(columns={"sharpe_net": "oos_sharpe"})  # slice table for OOS
    members = members.merge(oos, on=list(ranges))                                       # add column oos_sharpe
    
    points = cluster_points(members, members["oos_sharpe"], ranges, low, high)          # assign points with height y_oos
    k, labels = find_clusters(points, rolling["k_range"], rolling["ps_threshold"],      # cluster into sub-cluster
                              rolling["ps_splits"], rolling["min_cluster_size"])

    whole = len(members) >= rolling["min_cluster_size"] and bool((labels == -1).all())  # whether stay 1 cluster
    if whole:
        labels = np.zeros(len(members), dtype=int)                                      # still one cluster: 0
    return k, whole, members.assign(sub=labels)


def judge_subclusters(members, max_drop):
    """One row per sub-cluster: its medians on IS and OOS, and whether it won"""
    clusters = members[members["sub"] >= 0].groupby("sub").agg(
        size=("is_sharpe", "size"),
        median_is=("is_sharpe", "median"),
        median_oos=("oos_sharpe", "median"),
    ).reset_index()
    clusters["drop"] = (clusters["median_is"] - clusters["median_oos"]) / clusters["median_is"].abs()
    clusters["won"] = (clusters["median_oos"] > 0) & (clusters["drop"] < max_drop)
    return clusters


def oos_round(is_members, oos_rows, ranges, min_round_trips, rolling):
    """Split and judge every chosen cluster of one round; parent = the IS cluster it comes from"""
    chosen = is_members[is_members["chosen"]]                           # only keep chosen members from IS
    if chosen.empty:
        return pd.DataFrame(columns=[*ranges, *MEMBER_COLUMNS]), pd.DataFrame(columns=CLUSTER_COLUMNS)

    # Run through each parent chosen cluster
    all_members, all_subclusters = [], []
    for parent, members in chosen.groupby("cluster"):                   # parent = 0, members = all member in that chosen cluster
        members = members[[*ranges, "is_sharpe"]]                       # keep fast, slow, is_sharpe
        
        k, whole, members = split_on_oos(members, oos_rows, ranges, min_round_trips, rolling)
        subclusters = judge_subclusters(members, rolling["max_drop"])
        
        all_members.append(members.assign(parent=parent))
        all_subclusters.append(subclusters.assign(parent=parent, k=k, whole=whole))
    
    return pd.concat(all_members), pd.concat(all_subclusters)

# all_members = [table_parent_cluster1, table_parent_cluster2, ... ]
#  fast  slow  is_sharpe  oos_sharpe  sub  parent
#    10   100        1.1         0.9    0       0   ┐ table 1
#    11   105        0.9        -1.0    1       0   ┘ (300 lines)

#    60   150        0.5         0.4    0       2   ┐ table 2
#    61   152        0.6         0.5    0       2   ┘ (150 lines)

# all_subclusters = [sub11, sub12, .., sub21,..]
#  sub  size  median_is  median_oos  drop    won  parent  k  whole
#    0   160        1.0         0.9   0.1   True       0  2  False   ┐ bảng 1
#    1   140        1.0        -1.0   2.0  False       0  2  False   ┘

#    0   150        0.5         0.4   0.2   True       2  2   True   ← bảng 2
"""Choose the most stable cluster of models on IS with k-means, then pick its set"""
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from sweep import drop_rare_models

def scale_params(table, ranges):
    """Each parameter to 0-1 by its range"""
    return np.column_stack([(table[p] - first) / (last - first) for p, (first, last, _) in ranges.items()])

    # ranges = {"fast": [2, 100, 1], "slow": [3, 200, 1]}
    # table:  fast slow  ...        ->   [[0.1837, 0.2386],
    #          20   50  ...              [0.2041, 0.2386],
    #          22   50  ...              [0.1837, 0.2893]]
    #          20   60


def prediction_strength(points, k, n_splits, seed=0):
    """How well two random halves of the models agree on k clusters"""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_splits): 
        order = rng.permutation(len(points))                                            # [ 2 11  3 10  0  4  7  5 | 14 12  6  9 13  8  1 15]
        x = points[order[: len(points) // 2]]                                           # P2, P11, P3, P10, P0, P4, P7, P5     -> shape (8, 2)
        y = points[order[len(points) // 2:]]                                            # P14, P12, P6, P9, P13, P8, P1, P15   -> shape (8, 2)
        
        by_x = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x).predict(y)     # Y grouped by X's centres return   [2, 2, 2, 0, 0, 1, 1, 1]
        by_y = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(y)        # Y grouped by itself               [0, 0, 0, 1, 1, 1, 2, 2]
        
        shares = []
        
        for j in range(k):                              # example for group 1
            labels = by_x[by_y == j]                    # labels = [0, 0, 1]    centres x predict(y) for y in group 1 (clustered by y)
            n = len(labels)
            if n < 2:
                continue
            counts = np.bincount(labels)                # [2, 1]    2 models labelled "0", 1 model labelled "1"
            shares.append((counts * (counts - 1)).sum() / (n * (n - 1)))
            
            # each group generate c*(c-1)/2 good pairs in the same group. 
            # here group "0" generate 2C2 = 1, group "1" generate 1C2 = 0, group "2" generate => total generate 1
            # total n*(n-1)/2 pairs
        
        scores.append(min(shares, default=0.0))         # Y's worst cluster through groups
    
    return np.mean(scores)


def choose_k(points, k_range, threshold, n_splits):
    """The largest k whose prediction strength reaches the threshold, or None (keep cash)"""
    first, last = k_range
    ks = [k for k in range(first, last + 1) if k <= len(points) // 2]       # each half of points > k
    passing = [k for k in ks if prediction_strength(points, k, n_splits) >= threshold]
    return max(passing) if passing else None


def top_models(slice_table, min_round_trips, top_share):
    """The models k-means sees: enough round trips, then the top share by IS net Sharpe"""
    rows = drop_rare_models(slice_table, min_round_trips).dropna(subset=["sharpe_net"])
    return rows[rows["sharpe_net"] >= rows["sharpe_net"].quantile(1 - top_share)]


def choose_cluster(slice_table, ranges, min_round_trips, top_share, k_range, ps_threshold, ps_splits, min_cluster_size):
    """The most stable cluster of the IS chunk, stable in space and time"""
    # Start with input of one chunk's slice of table from rolling_sweep = 14 751 rows
    
    # Select good models enough round trips, then top 10%
    good = top_models(slice_table, min_round_trips, top_share)     

    # Rescale into points
    points = scale_params(good, ranges)

    # Select best k 
    k = choose_k(points, k_range, ps_threshold, ps_splits)
    if k is None:
        return None, {"k": None}                                                    # no real areas: cash

    # Run on good k
    labels = KMeans(n_clusters=k, n_init=10,random_state=0).fit_predict(points)     # [1, 1, 1, 0, 0, 0, 2, 2, 2]
    blocks = good.filter(like="sharpe_net_b").fillna(0)                             # keep only sharpe_net
    block_mean = blocks.groupby(labels).mean()                                      # mean of (elements) sharpe_net within one cluster (space)

    #    block_mean (for time)
    #    sharpe_net_b1  sharpe_net_b2  sharpe_net_b3  sharpe_net_b4
    # 0            1.5            1.5            1.5           1.50     <- (1.5 + 1.5 + 1.5) / 3
    # 1            0.9            1.1            1.0           1.00     <- b1: (0.9 + 0.8 + 1.0) / 3 = 0.9
    # 2            3.2            3.2            3.2          -0.01     <- b4: (-0.01 x 3) / 3 = -0.01

    stats = pd.DataFrame({
        "size": good.groupby(labels).size(),
        "mean": good.groupby(labels)["sharpe_net"].mean(),
        "std_space": good.groupby(labels)["sharpe_net"].std(),                      # std of (elements) sharpe_net  within one cluster (space) 
        
        "std_time": block_mean.std(axis=1),                                         # std between 4 sharpe_ne       within one cluster (time)
        "worst_block": block_mean.min(axis=1),
    })

    #    stats (total space + time)
    #    size  mean  std_space  std_time  worst_block
    # 0     3   1.5        1.0    0.0000         1.50
    # 1     3   1.0        0.1    0.0816         0.90
    # 2     3   3.0        0.0    1.6050        -0.01

    stats = stats[(stats["size"] >= min_cluster_size)                               # clean stats
                  & (stats["worst_block"] > 0)]  
    if stats.empty:
        return None, {"k": k}                                                       # no stable cluster: cash
    
    stats["score"] = stats["mean"] - stats["std_space"] - stats["std_time"]         # score for each row = each cluster 
    best = stats["score"].idxmax()                                                  # return cluster of highest score

    cluster = good[labels == best]
    centre = cluster[list(ranges)].mean().add_prefix("centre_")      # centre_fast, centre_slow, in grid units
    return cluster, {"k": k, **stats.loc[best].to_dict(),
                     **block_mean.loc[best].to_dict(),               # sharpe_net_b1 ... b4 of the cluster
                     **centre.to_dict()}            # return all point inside best cluster


def pick_set(cluster, ranges, n_models):
    """Select 5 models spread over chosen cluster: the model nearest each centre of 5-means"""
    points = scale_params(cluster, ranges)                                          # array of points [point 1, point 2,...]
    centres = KMeans(n_clusters=n_models, n_init=10, random_state=0).fit(points).cluster_centers_       # coordinate of 5 centres
    nearest = pairwise_distances_argmin(centres, points)                            # return location of 5 representative points: [25, 28, 7, 10, 14]
    return cluster.iloc[np.unique(nearest)]                                         # return 5 rows
"""IS: cluster the usuable models of IS chunk and choose up to 5 clusters, highest median first"""
import pandas as pd

from clustering import cluster_points, find_clusters, sharpe_bounds, usable_models


def rank_clusters(sharpe, labels, max_chosen):
    """One row per cluster: its size, its median IS net Sharpe, and whether it is chosen"""
    models = pd.DataFrame({"cluster": labels, "sharpe": sharpe.to_numpy()})
    models = models[models["cluster"] >= 0]                                     # remove models in cluster = -1 (small size cluster)
    
    clusters = models.groupby("cluster")["sharpe"].agg(size="size", median_is="median").reset_index()
    best = clusters[clusters["median_is"] > 0].nlargest(max_chosen, "median_is")
    clusters["chosen"] = clusters.index.isin(best.index)
    return clusters

    # index   cluster     size    median_is       chosen
    # 0       0           3       1.0             True
    # 1       1           3       0.4             True
    # 2       2           2       -0.15           False


def choose_clusters(is_rows, ranges, min_round_trips, rolling):
    """Cluster one IS chunk: k, every usable model with its cluster, and one row per cluster"""
    usable = usable_models(is_rows, min_round_trips)                # keep all models x have enough round_trips
    sharpe = usable["sharpe_net"]                                   
    low, high = sharpe_bounds(sharpe, rolling["sharpe_scale"])
    points = cluster_points(usable, sharpe, ranges, low, high)      # assign y to x, normalize points
    k, labels = find_clusters(points, rolling["k_range"], rolling["ps_threshold"],
                             rolling["ps_splits"], rolling["min_cluster_size"])

    clusters = rank_clusters(sharpe, labels, rolling["max_chosen"]) # look above
    chosen = clusters.loc[clusters["chosen"], "cluster"]            # filter only chosen cluster
    
    members = usable[list(ranges)].assign(is_sharpe=sharpe, cluster=labels)     
    members["chosen"] = members["cluster"].isin(chosen)
    
    #         fast  slow  is_sharpe  cluster  chosen
    # 0      10   100        0.9        2    True    ← group A, 120 model
    # 1      10   101        1.1        2    True
    # 120    60   150        0.4        0    True    ← group B, 120 model
    # 121    60   151        0.6        0    True
    # 240    30    40       -1.1        1   False    ← group C, median < 0
    # 241    30    41       -0.9        1   False
    # 360    80   180        3.0       -1   False    ← group D, only 50 models
    # 361    80   181        3.0       -1   False
    return k, members, clusters

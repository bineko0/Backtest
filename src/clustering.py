"""Each chunk: turn models into points and split them into k-means clusters"""
import numpy as np
from sklearn.cluster import KMeans

from sweep import drop_rare_models

def usable_models(chunk_rows, min_round_trips):
    """The models of one chunk with enough round trips and a net Sharpe (may <0)"""
    return drop_rare_models(chunk_rows, min_round_trips).dropna(subset=["sharpe_net"])


def scale_params(table, ranges):
    """Each parameter to 0-1 by its range"""
    return np.column_stack([(table[p] - first) / (last - first) for p, (first, last, _) in ranges.items()])

    # ranges = {"fast": [2, 100, 1], "slow": [3, 200, 1]}
    # table:  fast slow  ...        ->   [[0.1837, 0.2386],
    #          20   50  ...              [0.2041, 0.2386],
    #          22   50  ...              [0.1837, 0.2893]]
    #          20   60


def sharpe_bounds(sharpe, quantiles):
    """The net Sharpes that become 0 and 1: two quantiles of the chunks's usable models"""
    low, high = sharpe.quantile(quantiles)
    return low, high


def cluster_points(table, sharpe, ranges, low, high):
    """One point per model: its scaled parameters, then its scaled net Sharpe"""
    scaled = ((sharpe - low)/(high-low)).clip(0,1)
    return np.column_stack([scale_params(table, ranges), scaled])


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


def find_clusters(points, k_range, ps_threshold, ps_splits, min_size):
    """Choose k, split points with k-means, and label small cluster -1"""
    k = choose_k(points, k_range, ps_threshold, ps_splits)
    if k is None:
        return None, np.full(len(points), -1)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(points)            # labels = [0, 1, 2, 1, ...]
    sizes = np.bincount(labels)                                                             # sizes[labels] = [150, 40, 150, 40, ...]     counts models in each cluster
    return k, np.where(sizes[labels] >= min_size, labels, -1)                               # Keeps the label if the cluster is big enough, otherwise -1
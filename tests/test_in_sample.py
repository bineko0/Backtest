import numpy as np
import pandas as pd
import pytest

from in_sample import choose_clusters, rank_clusters

RANGES = {"fast": [2, 100, 1], "slow": [3, 200, 1]}
ROLLING = {"sharpe_scale": [0.05, 0.95], "k_range": [4, 4], "ps_threshold": 0, "ps_splits": 2,
           "min_cluster_size": 100, "max_chosen": 5}                # k is always 4: the test is about the ranking


def test_rank_clusters_matches_hand_example():
    sharpe = pd.Series([1.0, 1.2, 0.8, 0.3, 0.5, 0.4, -0.2, -0.1, 5.0])
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, -1])
    clusters = rank_clusters(sharpe, labels, max_chosen=5)
    assert clusters["cluster"].tolist() == [0, 1, 2]                # the -1 model is ignored, even with 5.0
    assert clusters["size"].tolist() == [3, 3, 2]
    assert clusters["median_is"].tolist() == pytest.approx([1.0, 0.4, -0.15])
    assert clusters["chosen"].tolist() == [True, True, False]       # cluster 2 loses money
    assert rank_clusters(sharpe, labels, max_chosen=1)["chosen"].tolist() == [True, False, False]


def make_area(fasts, slows, sharpes):
    """One row per model of a rectangle of the matrix; the Sharpes repeat in turn"""
    area = pd.DataFrame([{"fast": f, "slow": s, "round_trips": 10} for f in fasts for s in slows])
    area["sharpe_net"] = np.resize(sharpes, len(area))              # [0.9, 1.1] -> 0.9, 1.1, 0.9, ...
    return area


def make_is_rows():
    a = make_area(range(10, 20), range(100, 112), [0.9, 1.1])       # 120 models
    b = make_area(range(60, 70), range(150, 162), [0.4, 0.6])       # 120 models
    c = make_area(range(30, 40), range(40, 52), [-1.1, -0.9])       # 120 models that lose money
    d = make_area(range(80, 85), range(180, 190), [3.0])            # the best Sharpes, but only 50 models
    return pd.concat([a, b, c, d], ignore_index=True)


def test_choose_clusters_takes_good_large_areas():
    k, members, clusters = choose_clusters(make_is_rows(), RANGES, 3, ROLLING)
    assert k == 4
    assert sorted(clusters["median_is"]) == pytest.approx([-1.0, 0.5, 1.0])     # C, B, A: D is too small
    assert len(members) == 410
    assert set(members.loc[members["chosen"], "fast"]) == {*range(10, 20), *range(60, 70)}    # A and B
    assert (members.loc[members["fast"] >= 80, "cluster"] == -1).all()                        # D


def test_choose_clusters_keeps_at_most_max_chosen():
    _, members, _ = choose_clusters(make_is_rows(), RANGES, 3, {**ROLLING, "max_chosen": 1})
    assert set(members.loc[members["chosen"], "fast"]) == set(range(10, 20))                  # only A


def test_choose_clusters_without_a_k_chooses_nothing():
    k, members, clusters = choose_clusters(make_is_rows(), RANGES, 3, {**ROLLING, "ps_threshold": 1.01})
    assert k is None
    assert (members["cluster"] == -1).all() and not members["chosen"].any()
    assert clusters.empty
    assert list(clusters.columns) == ["cluster", "size", "median_is", "chosen"]               # columns stay
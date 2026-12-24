import numpy as np
import pandas as pd
import pytest

from choose import choose_cluster, choose_k, prediction_strength, scale_params, pick_set

def test_scale_params_first_is_0_middle_is_half_last_is_1():
    ranges = {"fast": [2, 100, 1], "slow": [10, 20, 1]}
    rows = pd.DataFrame({"fast": [2, 51, 100], "slow": [10, 15, 20], "sharpe_net": [1.0, 2.0, 3.0]})        # Row 1 = (2,10,1.0)     Row 2 = (51,15, 2.0)     Row 3 = (100,20, 3.0)
    points = scale_params(rows, ranges)                             
    assert points.shape == (3, 2)                                   # sharpe_net is not a feature
    assert points.tolist() == [[0, 0], [0.5, 0.5], [1, 1]]


def make_blobs(centres, n=30, spread=0.01, seed=0):
    """n points scattered tightly around each centre, in scaled (0-1) units"""
    rng = np.random.default_rng(seed)
    return np.vstack([np.array(c) + rng.normal(0, spread, size=(n, len(c))) for c in centres])


def test_prediction_strength_is_1_for_true_k_and_low_when_blobs_are_cut():
    points = make_blobs([(0.1, 0.1), (0.5, 0.9), (0.9, 0.2)])     # 3 blobs, 30 points each
    assert prediction_strength(points, 3, n_splits=5) == pytest.approx(1.0)
    assert prediction_strength(points, 6, n_splits=5) < 0.8      # each blob cut in two, differently in X and Y


def test_choose_k_finds_the_number_of_blobs_or_none():
    three = make_blobs([(0.1, 0.1), (0.5, 0.9), (0.9, 0.2)])
    two = make_blobs([(0.1, 0.1), (0.9, 0.9)])
    assert choose_k(three, [2, 6], threshold=0.8, n_splits=5) == 3
    assert choose_k(two, [2, 6], threshold=0.8, n_splits=5) == 2
    assert choose_k(three, [2, 6], threshold=1.01, n_splits=5) is None     # nothing can reach 1.01


RANGES = {"fast": [2, 100, 1], "slow": [3, 200, 1]}
NEAR = (range(10, 16), range(40, 52, 2))       # 6 x 6 = 36 models, a square in scaled units
FAR = (range(80, 86), range(150, 162, 2))      # another square, far away on the grid


def make_blob_table(fasts, slows, sharpes, blocks):
    """One row per model; sharpes repeat in turn, the block Sharpes are the same for every model"""
    table = pd.DataFrame([{"fast": f, "slow": s, "round_trips": 100} for f in fasts for s in slows])
    table["sharpe_net"] = np.resize(sharpes, len(table))         # [0.95, 1.05] -> 0.95, 1.05, 0.95, ...
    for b, value in enumerate(blocks, start=1):
        table[f"sharpe_net_b{b}"] = value
    return table


def blob_a():
    return make_blob_table(*NEAR, [0.95, 1.05], [0.9, 1.0, 1.1, 1.0])     # even in space and in time


def choose(*blobs, min_cluster_size=25):
    table = pd.concat(blobs, ignore_index=True)
    return choose_cluster(table, RANGES, min_round_trips=3, top_share=1.0, k_range=[2, 6],
                          ps_threshold=0.8, ps_splits=5, min_cluster_size=min_cluster_size)


def test_choose_cluster_stable_area_beats_the_best_single_model():
    b = make_blob_table(*FAR, [0.5, 2.5], [1.5] * 4)                     # holds the best model, 2.5
    cluster, info = choose(blob_a(), b)
    assert len(cluster) == 36 and cluster["fast"].max() == 15           # all of blob A
    assert info["k"] == 2
    assert info["score"] == pytest.approx(1.0 - 0.0507 - 0.0816, abs=1e-3)
    assert info["centre_fast"] == pytest.approx(12.5)                  # (10 + 15) / 2
    assert info["centre_slow"] == pytest.approx(45)                    # (40 + 50) / 2
    assert info["sharpe_net_b1"] == pytest.approx(0.9)                 # every model of A has 0.9 in block 1

def test_choose_cluster_gate_drops_a_cluster_that_loses_in_one_block():
    c = make_blob_table(*FAR, [3.0], [3.2, 3.2, 3.2, -0.01])             # its score would be 1.4
    cluster, _ = choose(blob_a(), c)
    assert cluster["fast"].max() == 15


def test_choose_cluster_time_std_penalises_uneven_blocks():
    d = make_blob_table(*FAR, [1.2], [0.2, 2.2, 0.2, 2.2])              # 1.2 - 0 - 1.15 = 0.05
    cluster, _ = choose(blob_a(), d)
    assert cluster["fast"].max() == 15


def test_choose_cluster_too_small_is_cash_and_a_flat_block_counts_0():
    b = make_blob_table(*FAR, [0.5, 2.5], [1.5] * 4)
    cluster, info = choose(blob_a(), b, min_cluster_size=37)
    assert cluster is None and info == {"k": 2}                             # 36 < 37: cash
    a = blob_a()
    a["sharpe_net_b2"] = np.nan                                             # flat in block 2 -> 0 -> worst block 0
    cluster, _ = choose(a, b)
    assert cluster["fast"].min() == 80                                      # A can't be chosen, B is


def test_pick_set_gives_5_different_models_spread_over_the_cluster():
    cluster = blob_a()
    chosen = pick_set(cluster, RANGES, n_models=5)
    assert len(chosen) == 5                                                 # np.unique: 5 rows = 5 different models
    assert chosen.index.isin(cluster.index).all()                           # all from the cluster
    for p in ["fast", "slow"]:
        span = chosen[p].max() - chosen[p].min()
        assert span >= 0.5 * (cluster[p].max() - cluster[p].min())          # cover at least half of the range
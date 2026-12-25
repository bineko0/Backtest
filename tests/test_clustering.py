import numpy as np
import pandas as pd
import pytest

from clustering import (choose_k, cluster_points, find_clusters, prediction_strength, scale_params,
                        sharpe_bounds, usable_models)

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


def test_usable_models_drops_few_round_trips_and_missing_sharpes():
    rows = pd.DataFrame({"round_trips": [5, 2, 7, 3], "sharpe_net": [1.2, 3.0, np.nan, -0.4]})
    usable = usable_models(rows, min_round_trips=3)
    assert usable["sharpe_net"].tolist() == [1.2, -0.4]              # 3.0 rests on 2 trades: out
    assert usable.index.tolist() == [0, 3]                           # rows keep their index


def test_sharpe_bounds_are_the_5th_and_95th_percentile():
    assert sharpe_bounds(pd.Series(range(21)), [0.05, 0.95]) == pytest.approx((1, 19))


def test_cluster_points_scales_and_clips_the_sharpe():
    table = pd.DataFrame({"fast": [20, 90, 92], "slow": [50, 150, 155]}, index=[7, 3, 5])   # any index works
    sharpe = pd.Series([1.0, -5.0, 3.0], index=table.index)
    points = cluster_points(table, sharpe, RANGES, low=-2, high=2)
    expected = np.array([[0.184, 0.239, 0.75], [0.898, 0.746, 0], [0.918, 0.772, 1]])
    assert points == pytest.approx(expected, abs=1e-3)
    assert np.linalg.norm(points[1, :2] - points[2, :2]) < 0.04      # neighbours in parameters
    assert np.linalg.norm(points[1] - points[2]) > 0.99              # far apart once the Sharpe counts


def test_find_clusters_labels_small_clusters_minus_1():
    big = make_blobs([(0.1, 0.1), (0.5, 0.9)], n=150)
    small = make_blobs([(0.9, 0.2)], n=40)
    points = np.vstack([big, small])                                 # rows 0-149, 150-299, 300-339
    k, labels = find_clusters(points, [2, 6], ps_threshold=0.8, ps_splits=5, min_size=100)
    assert k == 3
    assert (labels[300:] == -1).all()                                # 40 < 100
    first, second = set(labels[:150]), set(labels[150:300])
    assert len(first) == len(second) == 1                            # each big blob has one label
    assert first != second and -1 not in first | second


def test_find_clusters_without_a_k_gives_none_and_all_minus_1():
    points = make_blobs([(0.1, 0.1), (0.9, 0.9)])
    k, labels = find_clusters(points, [2, 3], ps_threshold=1.01, ps_splits=2, min_size=10)
    assert k is None
    assert labels.tolist() == [-1] * 60

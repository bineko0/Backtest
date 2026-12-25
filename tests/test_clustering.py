import numpy as np
import pandas as pd
import pytest

from clustering import choose_k, prediction_strength, scale_params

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



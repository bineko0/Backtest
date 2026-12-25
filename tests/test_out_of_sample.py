import numpy as np
import pandas as pd
import pytest

from out_of_sample import judge_subclusters, oos_round, split_on_oos
from test_in_sample import RANGES, make_area                        # same made-up areas as the IS tests

ROLLING = {"sharpe_scale": [0.05, 0.95], "k_range": [2, 2], "ps_threshold": 0, "ps_splits": 2,
           "min_cluster_size": 100, "max_drop": 0.5}                # k is always 2: the test is about the split


def make_members(area, is_sharpe=1.0):
    """The IS side of an area: its parameters and one IS Sharpe for every model"""
    return area[["fast", "slow"]].assign(is_sharpe=is_sharpe)


def make_good_and_bad():
    """300 models: the first 160 have OOS Sharpes near 1, the other 140 near -1"""
    return make_area(range(10, 25), range(100, 120), [0.95, 1.05] * 80 + [-1.05, -0.95] * 70)


def test_judge_subclusters_matches_hand_example():
    members = pd.DataFrame({
        "sub":        [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, -1],
        "is_sharpe":  [1.3, 1.5, 1.6, 1.2, 1.3, 1.4, 0.7, 0.8, 0.9, 0.2, 0.3, 0.4, 9],
        "oos_sharpe": [1.2, 1.3, 1.5, 0.1, 0.2, 0.4, 1.4, 1.5, 1.6, -0.2, -0.1, 0.0, 9],
    })
    clusters = judge_subclusters(members, max_drop=0.5)
    assert clusters["sub"].tolist() == [0, 1, 2, 3]                 # -1 is ignored
    assert clusters["size"].tolist() == [3, 3, 3, 3]
    assert clusters["drop"].tolist() == pytest.approx([0.2 / 1.5, 1.1 / 1.3, -0.7 / 0.8, 0.4 / 0.3])
    assert clusters["won"].tolist() == [True, False, True, False]   # 1 dropped too much, 3 loses money


def test_judge_subclusters_max_drop_is_a_share_of_median_is():
    members = pd.DataFrame({                                        # one model per sub-cluster: it is the median
        "sub":        [0, 1, 2, 3, 4],
        "is_sharpe":  [1.5, 1.5, 0.6, -0.2, -0.4],
        "oos_sharpe": [0.8, 0.75, 0.2, 0.5, -0.1],
    })
    clusters = judge_subclusters(members, max_drop=0.5)
    assert clusters["won"].tolist() == [True, False, False, True, False]    # 1 lost exactly half: out


def test_split_on_oos_separates_what_held_up_from_what_did_not():
    area = make_good_and_bad()
    k, whole, members = split_on_oos(make_members(area), area, RANGES, 3, ROLLING)
    assert k == 2 and not whole
    assert sorted(members["sub"].value_counts()) == [140, 160]
    assert set(members.loc[members["oos_sharpe"] > 0, "sub"]) != set(members.loc[members["oos_sharpe"] < 0, "sub"])


def test_split_on_oos_keeps_a_cluster_whole_when_the_pieces_are_too_small():
    area = make_area(range(10, 20), range(100, 115), [0.9, 1.1])    # 150 models: no split gives 2 x 100
    _, whole, members = split_on_oos(make_members(area), area, RANGES, 3, ROLLING)
    assert whole and members["sub"].tolist() == [0] * 150


def test_split_on_oos_drops_a_cluster_with_too_few_usable_models():
    area = make_area(range(10, 18), range(100, 110), [0.9, 1.1])    # 80 models
    _, whole, members = split_on_oos(make_members(area), area, RANGES, 3, ROLLING)
    assert not whole and members["sub"].tolist() == [-1] * 80


def test_split_on_oos_leaves_out_members_with_few_oos_round_trips():
    area = make_good_and_bad()
    area.loc[0, "round_trips"] = 2                                  # model 10/100
    _, _, members = split_on_oos(make_members(area), area, RANGES, 3, ROLLING)
    assert len(members) == 299
    assert not ((members["fast"] == 10) & (members["slow"] == 100)).any()


def make_round():
    """Two chosen IS clusters (0 and 2) and one that is not chosen (1), with their OOS rows"""
    good, bad = make_good_and_bad(), make_area(range(60, 75), range(150, 170), [2.0])
    other = make_area(range(40, 50), range(60, 72), [0.4, 0.6])
    oos_rows = pd.concat([good, bad, other], ignore_index=True)
    is_members = pd.concat([make_members(good).assign(cluster=0, chosen=True),
                            make_members(bad).assign(cluster=1, chosen=False),
                            make_members(other).assign(cluster=2, chosen=True)], ignore_index=True)
    return is_members, oos_rows


def test_oos_round_judges_every_chosen_cluster():
    is_members, oos_rows = make_round()
    members, clusters = oos_round(is_members, oos_rows, RANGES, 3, ROLLING)
    assert set(members["parent"]) == set(clusters["parent"]) == {0, 2}          # 1 was not chosen
    assert clusters.loc[clusters["parent"] == 0, "won"].sum() == 1              # the good half: 1.0 -> 1.0
    assert clusters.loc[clusters["parent"] == 2, "whole"].tolist() == [True]    # 120 models: kept whole


def test_oos_round_without_a_chosen_cluster_is_empty_with_the_same_columns():
    is_members, oos_rows = make_round()
    full = oos_round(is_members, oos_rows, RANGES, 3, ROLLING)
    empty = oos_round(is_members.assign(chosen=False), oos_rows, RANGES, 3, ROLLING)
    for table, expected in zip(empty, full):
        assert table.empty and list(table.columns) == list(expected.columns)
import numpy as np
import pandas as pd
import pytest

from config import load_config
from score import choose_model, cluster_scores, score_models
from sweep import drop_rare_models, expand_range


SHARPES = [[0.8, 0.8, 0.8, 0.0, 1.5],
           [0.9, 0.9, 0.9, 2.7, 1.5],
           [1.0, 1.0, 1.0, 0.0, 1.5]]       # cell 4/14 becomes NaN in the tests


def make_hand_table():
    rows = [{"fast": fast, "slow": slow, "round_trips": 100, "sharpe_net": SHARPES[i][j]}
            for i, fast in enumerate([2, 3, 4]) 
            for j, slow in enumerate([10, 11, 12, 13, 14])]
    table = pd.DataFrame(rows)
    table.loc[(table["fast"] == 4) & (table["slow"] == 14), "round_trips"] = 2          # change one cell
    return drop_rare_models(table, 15)                                                  # drop one cell


def test_cluster_scores_matches_hand_example():
    matrix = np.array(SHARPES)
    matrix[2, 4] = np.nan                                   # assign NaN value
    average, std = cluster_scores(matrix, [1, 1])           # radius 1 - 1  
    assert average.shape == (3, 5)                          # same shape as original matrix
    assert average[1, 1:4] == pytest.approx([0.9, 0.9, np.nan], nan_ok=True)
    assert std[1, 1:4] == pytest.approx([0.0816, 0.7379, np.nan], abs=1e-4, nan_ok=True)
    assert np.isnan(average).sum() == 13                    # 15 models, only 2 have a full window


def test_score_belongs_to_the_middle_model():
    scored = score_models(make_hand_table(), ["fast", "slow"], [1, 1])
    assert len(scored) == 15                                # no row is lost
    kept = scored.dropna(subset="score")
    assert kept[["fast", "slow"]].values.tolist() == [[3, 11], [3, 12]]         # only 2 remains
    assert kept["score"].tolist() == pytest.approx([0.8184, 0.1621], abs=1e-4)  # check score


def test_score_models_works_with_three_parameters():
    rows = [{"period": p, "buy_below": b, "sell_above": s, "sharpe_net": p / 10}
            for p in [4, 5, 6] 
            for b in [29, 30, 31] 
            for s in [69, 70, 71]]
    kept = score_models(pd.DataFrame(rows), ["period", "buy_below", "sell_above"], [1, 1, 1]).dropna()      # radius 1 - 1 - 1
    assert kept[["period", "buy_below", "sell_above"]].values.tolist() == [[5, 30, 70]]                     # only 1 cell suitable
    assert kept["score"].tolist() == pytest.approx([0.4184], abs=1e-4)      # 0.5 - 0.0816


def test_choose_model_compares_timeframes():
    good = score_models(make_hand_table(), ["fast", "slow"], [1, 1])
    worse = good.assign(score=good["score"] - 0.5)
    chosen = choose_model({"1h": worse, "4h": good})
    assert [chosen["fast"], chosen["slow"], chosen["data_frequency"]] == [3, 11, "4h"]


def test_full_sma_matrix_has_11036_full_windows():
    sma = load_config()["sweep"]["sma"]
    rows = [{"fast": fast, "slow": slow, "sharpe_net": 1.0}
            for fast in expand_range(*sma["fast"]) 
            for slow in expand_range(*sma["slow"]) if fast < slow]
    scored = score_models(pd.DataFrame(rows), ["fast", "slow"], sma["window"])
    assert scored["score"].count() == 11036                 # the number in PLAN.md
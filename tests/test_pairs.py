import pandas as pd
import pytest

from pairs import inverse_vol_weights, make_portfolio, pick_leader, pick_partner
from rolling import make_chunks
from strategies import SMACrossover
from test_rolling import make_random_prices


def test_pick_leader_is_the_highest_oos_sharpe():
    members = pd.DataFrame({"oos_sharpe": [0.8, 1.9, -0.2, 1.4]}, index=[10, 11, 12, 13])
    assert pick_leader(members) == 11                       # the index, not the position
    members.loc[13, "oos_sharpe"] = 1.9
    assert pick_leader(members) == 11                       # a tie: the first one


def test_pick_partner_is_the_least_correlated_with_the_leader():
    returns = pd.DataFrame({"L": [1, 2, 3, 4], "C1": [2, 4, 6, 8], "C2": [4, 3, 2, 1], "C3": [1, 3, 2, 4]})
    assert pick_partner(returns, "L") == "C2"
    assert pick_partner(returns.drop(columns="C2"), "L") == "C3"


def test_inverse_vol_weights_give_the_calmer_model_more_money():
    returns = pd.DataFrame({"L": [0.02, -0.02, 0.02, -0.02], "P": [0.01, -0.01, 0.01, -0.01]})
    assert inverse_vol_weights(returns).tolist() == pytest.approx([1 / 3, 2 / 3])


def make_oos():
    """Three clusters written by hand: 0/0 and 2/0 won, 0/1 lost"""
    members = pd.DataFrame(
        [[5, 20, 1.2, 0, 0], [6, 30, 1.9, 0, 0], [8, 40, 0.5, 0, 0], [9, 45, -0.3, 0, 0],
         [10, 50, 2.5, 0, 1], [12, 50, 2.0, 0, 1],
         [15, 60, 0.7, 2, 0], [20, 60, 1.1, 2, 0], [20, 80, 0.9, 2, 0]],
        columns=["fast", "slow", "oos_sharpe", "parent", "sub"])
    clusters = pd.DataFrame({"parent": [0, 0, 2], "sub": [0, 1, 0], "won": [True, False, True]})
    return members, clusters


def build(prices, any_winner=True):
    """make_portfolio on the hand-written tables, with OOS = the first chunk"""
    members, clusters = make_oos()
    if not any_winner:
        clusters["won"] = False
    start, end = make_chunks(prices.index, 150)[0]
    return make_portfolio(members, clusters, prices, start, end, SMACrossover, ["fast", "slow"], 0.0015, n_jobs=1)


def test_make_portfolio_takes_one_pair_from_each_winning_cluster():
    portfolio = build(make_random_prices())
    assert portfolio["role"].tolist() == ["leader", "partner"] * 2
    assert portfolio["parent"].tolist() == [0, 0, 2, 2]
    assert portfolio["sub"].tolist() == [0, 0, 0, 0]                    # nothing from the losing 0/1
    leaders = portfolio[portfolio["role"] == "leader"]
    assert leaders["oos_sharpe"].tolist() == [1.9, 1.1]                 # the best of each cluster
    assert (portfolio["oos_sharpe"] > 0).all()


def test_make_portfolio_weights_give_equal_money_per_cluster_and_equal_risk_in_a_pair():
    portfolio = build(make_random_prices())
    assert portfolio["weight"].sum() == pytest.approx(1)
    for _, pair in portfolio.groupby("parent"):
        assert pair["weight"].sum() == pytest.approx(1 / 2)
        risk = pair["weight"] * pair["oos_vol"]
        assert risk.iloc[0] == pytest.approx(risk.iloc[1])


def test_make_portfolio_without_a_winner_is_empty_with_the_same_columns():
    prices = make_random_prices()
    empty = build(prices, any_winner=False)
    assert empty.empty and list(empty.columns) == list(build(prices).columns)


def test_make_portfolio_never_looks_after_the_oos_chunk():
    prices = make_random_prices()
    _, end = make_chunks(prices.index, 150)[0]
    changed = prices.copy()
    changed.loc[changed.index > end] *= 3                               # only bars after OOS
    pd.testing.assert_frame_equal(build(prices), build(changed))
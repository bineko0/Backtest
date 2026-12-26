import pandas as pd
import pytest

from compare import buy_and_hold, compare_rows, cut_dates
from metrics import summarize
from portfolio import trade_portfolio
from strategies import SMACrossover
from test_rolling import make_prices, make_random_prices


def test_cut_dates_starts_the_equity_at_1_again():
    prices = make_prices([100, 110, 121, 133.1])
    hold = buy_and_hold(prices, prices.index[0], prices.index[3], 0)
    assert hold["equity_net"].tolist() == pytest.approx([1, 1.1, 1.21, 1.331])
    cut = cut_dates(hold, prices.index[2], prices.index[3])
    assert cut["equity_net"].tolist() == pytest.approx([1.1, 1.21])


def test_compare_rows_cuts_the_portfolio_and_buy_and_hold_to_the_same_dates():
    prices = make_random_prices()                                    # 2020-01-01 to 2021-05-14
    start, end = prices.index[0], prices.index[-1]
    rows = pd.DataFrame({"fast": [5, 10], "slow": [20, 50], "weight": [0.5, 0.5]})
    live = trade_portfolio(rows, SMACrossover, ["fast", "slow"], prices, start, end, 0.0015)
    hold = buy_and_hold(prices, start, end, 0.0015)

    table = compare_rows("sma_1d", live, hold, {"live": (start, end), "compare": ("2020-06-01", "2020-12-31")})
    assert [(row["span"], row["run"]) for row in table] == [
        ("live", "portfolio"), ("live", "buy_and_hold"), ("compare", "portfolio"), ("compare", "buy_and_hold")]
    assert (table[2]["start"], table[2]["end"]) == (table[3]["start"], table[3]["end"])

    expected = summarize(hold)
    assert {key: table[1][key] for key in expected} == pytest.approx(expected)
    assert table[0]["round_trips"] == live["entries"].sum()          # counted per model
    assert (table[1]["round_trips"], table[3]["round_trips"]) == (1, 0)     # bought before the cut: no new trade
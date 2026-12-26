import numpy as np
import pandas as pd
import pytest

from portfolio import combine, trade_portfolio
from engine import run_backtest
from live import LIVE_COLUMNS, cash, join_live, live_round, restart_equity
from metrics import daily_returns, sharpe
from rolling import make_chunks, make_rounds
from strategies import BuyAndHold, SMACrossover
from test_rolling import make_prices, make_random_prices


def test_cash_has_zero_returns_and_flat_equity():
    index = make_prices([100, 110, 99, 120]).index                   # prices move, cash doesn't
    result = cash(index)
    assert result.index.equals(index)                                # exactly these bars
    assert list(result.columns) == LIVE_COLUMNS
    assert (result[["position", "turnover", "entries", "gross", "net"]] == 0).all().all()
    assert (result[["equity_gross", "equity_net"]] == 1).all().all()


def test_cash_has_the_same_columns_as_a_traded_set():
    prices = make_prices([100, 110, 121])
    hold = run_backtest(prices, BuyAndHold().generate_signals(prices), 0)
    traded = combine([hold], pd.Series([1.0]))                       # a "set" of one model
    assert list(cash(prices.index).columns) == list(traded.columns)


def make_part(index, returns):
    """A live chunk with these bar returns, its own equity starting at 1"""
    part = cash(index)
    part["gross"] = part["net"] = returns
    return restart_equity(part)


def test_join_live_makes_one_equity_curve():
    index = make_prices([100] * 6).index
    parts = [make_part(index[:2], [0, 0.10]), cash(index[2:4]), make_part(index[4:], [0, 0.10])]
    live = join_live(parts)
    assert live["equity_net"].tolist() == pytest.approx([1, 1.1, 1.1, 1.1, 1.1, 1.21])
    assert live.index.equals(index)                                  # no bar lost, none twice


PRICES = make_random_prices()
CHUNKS = make_chunks(PRICES.index, 150)                              # round 1: IS, OOS, live


def trade_round_1(rows):
    """live_round on made-up prices"""
    return live_round(rows, make_rounds(3)[0], CHUNKS, PRICES, SMACrossover, ["fast", "slow"], 0.0015)


def test_live_round_trades_the_portfolio_on_the_live_chunk():
    rows = pd.DataFrame({"fast": [5, 10], "slow": [20, 50], "weight": [0.4, 0.6]})
    part, row = trade_round_1(rows)
    oos, live = [trade_portfolio(rows, SMACrossover, ["fast", "slow"], PRICES, *chunk, 0.0015) for chunk in CHUNKS[1:]]
    pd.testing.assert_frame_equal(part, live)
    assert row["oos_sharpe"] == sharpe(daily_returns(oos["equity_net"]))
    assert row["live_sharpe"] == sharpe(daily_returns(live["equity_net"]))
    assert (row["round"], row["n_models"], row["round_trips"]) == (1, 2, live["entries"].sum())


def test_live_round_without_a_portfolio_is_cash():
    part, row = trade_round_1(pd.DataFrame(columns=["fast", "slow", "weight"]))
    assert part.index.equals(PRICES.index[-150:])                    # exactly the live chunk
    assert part["equity_net"].iloc[-1] == 1
    assert np.isnan(row["oos_sharpe"]) and np.isnan(row["live_sharpe"])
    assert (row["n_models"], row["round_trips"]) == (0, 0)
import pandas as pd

from after_choose import combine
from engine import run_backtest
from live import LIVE_COLUMNS, cash
from strategies import BuyAndHold
from test_rolling import make_prices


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
    assert set(cash(prices.index).columns) == set(traded.columns) | {"entries"}
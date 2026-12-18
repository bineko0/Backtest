import pandas as pd
import pytest 

from engine import run_backtest, extract_trades


# Set up hand example 5 bar, 1 buy, 1 sell
def make_bars():
    dates = pd.date_range("2020-01-01", periods = 5, freq="h", tz="UTC", name="Date")
    prices = pd.DataFrame({"Open":  [100, 100, 100, 110, 108.9],
                           "Close": [100, 105, 110,  99, 100]}, index=dates)
    signal = pd.Series([0, 1, 1, 0, 0], index=dates)
    return prices, signal


def test_engine_matches_hand_table():
    prices, signal = make_bars()
    result = run_backtest(prices, signal, 0.001)

    assert result["position"].tolist() == [0, 0, 1, 1, 0]
    assert result["gross"].tolist() == pytest.approx([0, 0, 0.10, -0.10, 0.10])
    assert result["net"].tolist()   == pytest.approx([0, 0, 0.099, -0.10, 0.099])
    assert result["equity_gross"].iloc[-1] - 1 == pytest.approx(0.089)
    assert result["equity_net"].iloc[-1] - 1   == pytest.approx(0.0870209)


def test_zero_cost_net_equals_gross():
    prices, signal = make_bars()
    result = run_backtest(prices, signal, 0)
    assert result["net"].tolist() == result["gross"].tolist()  # costs are the only gap between gross and net


def test_future_price_does_not_change_past():
    prices, signal = make_bars()
    
    changed = prices.copy()                                     # copy, so the original prices stay untouched
    changed.loc[changed.index[3], "Close"] = 50                 # bar 4 close: 99 -> 50

    before = run_backtest(prices, signal, 0.001)
    after = run_backtest(changed, signal, 0.001)

    pd.testing.assert_frame_equal(before.iloc[:3], after.iloc[:3])  # bars 1-3 identical
    assert not before.iloc[3:].equals(after.iloc[3:])           # bars 4-5 do change, so the test is not empty


def test_no_shift_shows_lookahead():
    prices, signal = make_bars()
    result = run_backtest(prices, signal, cost_rate=0.001, shift=0)       # wrong on purpose: trade on the same bar's signal
    # Holds bars 2-3: 1.05 (bar 2) x 0.9524 (gap 105 -> 100) x 1.10 (bar 3) = 1.10
    assert result["equity_gross"].iloc[-1] - 1 == pytest.approx(0.10)   # +10%, not the correct +8.9%


# Original sample with 5 bars
def test_trades_one_closed_trade():
    prices, signal = make_bars()
    result = run_backtest(prices, signal, 0.001)
    trades = extract_trades(prices, result)

    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["entry_time"] == prices.index[2]
    assert t["entry_price"] == 100
    assert t["exit_time"] == prices.index[4]
    assert t["exit_price"] == pytest.approx(108.9)
    assert t["gross_return"] == pytest.approx(0.089)
    assert t["net_return"] == pytest.approx(0.0870209)
    assert t["bars_held"] == 2
    assert t["status"] == "closed"


# Change signal [0, 1, 1, 1, 1]
def test_trades_open_at_end_is_kept():
    prices, _ = make_bars()
    signal = pd.Series([0, 1, 1, 1, 1], index=prices.index)
    result = run_backtest(prices, signal, 0.001)
    trades = extract_trades(prices, result)

    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["status"] == "open"
    assert pd.isna(t["exit_time"])
    assert pd.isna(t["exit_price"])
    assert t["gross_return"] == pytest.approx(0.0)
    assert t["net_return"] == pytest.approx(1.099 * 0.9 * 110 / 108.9 - 1)
    assert t["bars_held"] == 3


def test_no_trades_gives_empty_table():
    prices, _ = make_bars()
    signal = pd.Series([0, 0, 0, 0, 0], index=prices.index)
    result = run_backtest(prices, signal, 0.001)
    trades = extract_trades(prices, result)

    assert len(trades) == 0
    assert "net_return" in trades.columns   # still has the right columns
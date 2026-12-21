import numpy as np
import pandas as pd
import pytest

from metrics import cumulative_return, daily_returns, sharpe, max_drawdown, drawdown, summarize


def make_equity(values, freq="D"):
    dates = pd.date_range("2020-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=dates)


def test_worked_example():
    equity = make_equity([1.10, 0.99, 1.089, 1.089])
    assert cumulative_return(equity) == pytest.approx(0.089)
    assert daily_returns(equity).tolist() == pytest.approx([0.10, -0.10, 0.10, 0])
    assert sharpe(daily_returns(equity)) == pytest.approx(4.9886, abs=1e-4)
    assert max_drawdown(equity) == pytest.approx(-0.10)


def test_drawdown_peak_starts_at_one():                     # include considering 1st day
    equity = make_equity([0.90, 1.20])                      # loses 10% on day 1, then recovers
    assert max_drawdown(equity) == pytest.approx(-0.10)     # without the clip this would be 0


def test_sharpe_is_nan_when_flat():
    equity = make_equity([1.0, 1.0, 1.0])       # never trades
    assert np.isnan(sharpe(daily_returns(equity)))


def test_hourly_bars_become_daily_returns():
    equity = make_equity(np.linspace(1, 1.47, 48), freq="h")   # 48 hours = 2 days
    result = daily_returns(equity)
    assert len(result) == 2                                     # one return per day, not per hour
    assert result.tolist() == pytest.approx([0.23, 1.47 / 1.23 - 1])


def test_drawdown_series():
    equity = make_equity([1.0, 1.0, 1.10, 0.99, 1.089])            # equity_gross of the 5-bar engine example
    assert drawdown(equity).tolist() == pytest.approx([0, 0, 0, -0.10, -0.01])


def test_summarize():
    dates = pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC")
    result = pd.DataFrame({
         "position": [0, 0, 1, 1, 0],
        "equity_gross": [1.0, 1.0, 1.10, 0.99, 1.089],
        "equity_net": [1.0, 1.0, 1.099, 0.9891, 1.0870209],
        "turnover": [0, 0, 1, 0, 1],
    }, index=dates)
    row = summarize(result)
    assert row["cum_gross"] == pytest.approx(0.089)
    assert row["cum_net"] == pytest.approx(0.0870209)
    assert row["max_dd_net"] == pytest.approx(-0.10)                # 0.9891 / 1.099 - 1
    assert row["buys_sells"] == 2
    assert row["round_trips"] == 1
    assert row["time_invested"] == pytest.approx(0.4)               # 2 of 5 bars
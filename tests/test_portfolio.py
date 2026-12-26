import pandas as pd
import pytest

from portfolio import close_out, combine, run_on_chunk, daily_net_returns, trade_portfolio
from engine import run_backtest
from rolling import make_chunks
from strategies import BuyAndHold, SMACrossover
from test_rolling import make_prices, make_random_prices        # same made-up prices as the chunk tests
from metrics import daily_returns, summarize


def test_daily_net_returns_are_the_daily_returns_of_the_chunk():
    prices = make_random_prices()
    start, end = make_chunks(prices.index, 150)[1]
    expected = daily_returns(run_on_chunk(SMACrossover(20, 50), prices, start, end, 0.0015)["equity_net"])
    pd.testing.assert_series_equal(daily_net_returns(SMACrossover(20, 50), prices, start, end, 0.0015), expected)


def test_close_out_charges_one_exit_when_the_chunk_ends_long():
    prices = make_prices([100, 110, 121, 121])
    result = run_backtest(prices, BuyAndHold().generate_signals(prices), 0.0015)     # long from day 2 to the end
    closed = close_out(result, 0.0015)
    assert closed["net"].tolist() == pytest.approx([0, 0.0985, 0.10, -0.0015])
    assert closed["equity_net"].iloc[-1] == pytest.approx(1.0985 * 1.10 * 0.9985)
    assert result["net"].iloc[-1] == 0                                                # the input is not changed


def test_close_out_changes_nothing_when_the_chunk_ends_flat():
    prices = make_prices([100, 110, 121, 121])
    result = run_backtest(prices, pd.Series([1, 1, 0, 0], index=prices.index), 0.0015)   # position 0, 1, 1, 0
    pd.testing.assert_frame_equal(close_out(result, 0.0015), result)


def test_run_on_chunk_is_the_engine_on_that_chunk_plus_the_exit_cost():
    prices = make_random_prices()
    start, end = make_chunks(prices.index, 150)[1]                                   # chunk 2
    signal = SMACrossover(20, 50).generate_signals(prices)                           # full history
    expected = close_out(run_backtest(prices.loc[start:end], signal.loc[start:end], 0.0015), 0.0015)
    result = run_on_chunk(SMACrossover(20, 50), prices, start, end, 0.0015)
    pd.testing.assert_frame_equal(result, expected)                                  # same as by hand

    hold = run_on_chunk(BuyAndHold(), prices, start, end, 0.0015)                    # Buy & Hold ends long
    assert hold["net"].iloc[-1] == pytest.approx(hold["gross"].iloc[-1] - 0.0015)    # so it paid the exit


def test_combine_adds_up_equity_with_no_rebalancing():
    prices = make_prices([100, 100, 110, 121])
    flat = run_backtest(prices, pd.Series(0, index=prices.index), 0)          # A: never trades
    hold = run_backtest(prices, BuyAndHold().generate_signals(prices), 0)     # B: +10%, then +10%
    set_ = combine([flat, hold], pd.Series([0.5, 0.5], index=["A", "B"]))
    assert set_["equity_net"].tolist() == pytest.approx([1, 1, 1.05, 1.105])
    assert set_["net"].tolist() == pytest.approx([0, 0, 0.05, 1.105 / 1.05 - 1])   # 5.24%, not 5%: B's share grew
    assert set_["position"].tolist() == pytest.approx([0, 0.5, 0.5, 0.5])


def test_combine_with_all_weight_on_one_model_is_that_model():
    prices = make_random_prices()
    flat = run_backtest(prices, pd.Series(0, index=prices.index), 0.0015)
    hold = run_backtest(prices, BuyAndHold().generate_signals(prices), 0.0015)
    set_ = combine([flat, hold], [0, 1])
    pd.testing.assert_series_equal(set_["net"], hold["net"], check_names=False)


def test_combine_counts_the_models_that_buy_on_each_bar():
    prices = make_prices([100, 100, 110, 121])
    a = run_backtest(prices, pd.Series([1, 1, 1, 1], index=prices.index), 0)      # buys on bar 2
    b = run_backtest(prices, pd.Series([0, 1, 0, 0], index=prices.index), 0)      # buys on bar 3, sells on bar 4
    set_ = combine([a, b], [0.5, 0.5])
    assert set_["entries"].tolist() == [0, 1, 1, 0]
    assert summarize(set_)["round_trips"] == 0                                    # turnover is 0.5 there, never 1


def test_trade_portfolio_is_combine_of_every_model_on_the_chunk():
    prices = make_random_prices()
    start, end = make_chunks(prices.index, 150)[2]
    rows = pd.DataFrame({"fast": [5, 10], "slow": [20, 50], "role": ["leader", "partner"], "weight": [0.4, 0.6]})
    by_hand = combine([run_on_chunk(SMACrossover(5, 20), prices, start, end, 0.0015),
                       run_on_chunk(SMACrossover(10, 50), prices, start, end, 0.0015)], [0.4, 0.6])
    result = trade_portfolio(rows, SMACrossover, ["fast", "slow"], prices, start, end, 0.0015)
    pd.testing.assert_frame_equal(result, by_hand)
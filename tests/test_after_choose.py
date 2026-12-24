import pandas as pd
import pytest

from after_choose import close_out, combine, passes_oos, run_chosen_models, set_weights
from engine import run_backtest
from rolling import make_chunks
from strategies import BuyAndHold, SMACrossover
from test_rolling import make_prices, make_random_prices        # same made-up prices as the chunk tests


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


def test_run_chosen_models_gives_one_closed_out_result_per_model():
    prices = make_random_prices()
    start, end = make_chunks(prices.index, 150)[1]                                   # chunk 2
    results = run_chosen_models([SMACrossover(20, 50), BuyAndHold()], prices, start, end, 0.0015)
    assert len(results) == 2
    signal = SMACrossover(20, 50).generate_signals(prices)
    expected = close_out(run_backtest(prices.loc[start:end], signal.loc[start:end], 0.0015), 0.0015)
    pd.testing.assert_frame_equal(results[0], expected)                              # same as by hand
    hold = results[1]                                                                # Buy & Hold ends long
    assert hold["net"].iloc[-1] == pytest.approx(hold["gross"].iloc[-1] - 0.0015)    # so it paid the exit


def test_set_weights_matches_hand_example():
    names = ["A", "B", "C"]
    corr = pd.DataFrame([[1, 0.9, 0.5], [0.9, 1, 0.5], [0.5, 0.5, 1]], index=names, columns=names)
    weights = set_weights(corr, min_avg_corr=0.1)
    assert weights.tolist() == pytest.approx([0.294, 0.294, 0.412], abs=1e-3)
    assert weights.sum() == pytest.approx(1.0)


def test_set_weights_floor_stops_a_negative_weight():
    names = ["A", "B", "C"]
    corr = pd.DataFrame([[1, 0.9, -0.3], [0.9, 1, -0.1], [-0.3, -0.1, 1]], index=names, columns=names)
    weights = set_weights(corr, min_avg_corr=0.1)          # averages 0.3, 0.4, -0.2 -> C floored to 0.1
    assert (weights > 0).all()
    assert weights.tolist() == pytest.approx([0.2105, 0.1579, 0.6316], abs=1e-3)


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


@pytest.mark.parametrize("is_sharpe, oos_sharpe, expected", [
    (3, 1, False),               # kept only 1/3 of its Sharpe: decay
    (2, 1.2, True),              # kept 60%
    (-1, 0.5, False),            # lost money on IS: the ratio alone would pass it
    (2, float("nan"), False),    # no trades on OOS
    (1, 0.5, True),              # exactly half: on the line still passes
])
def test_passes_oos_matches_hand_examples(is_sharpe, oos_sharpe, expected):
    assert bool(passes_oos(is_sharpe, oos_sharpe, min_sharpe=0, min_ratio=0.5)) == expected
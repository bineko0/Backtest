from functools import partial

import numpy as np
import pandas as pd
import pytest

from engine import run_backtest
from metrics import summarize
from strategies import RSIStrategy, SMACrossover
from sweep import drop_rare_models, expand_range, make_rsi_models, make_sma_models, run_model, run_parallel, to_matrix
from config import load_config
from save import save_sweep

def make_prices(closes):
    dates = pd.date_range("2020-01-01", periods = len(closes), freq="D", tz = "UTC")
    close = pd.Series(closes, index=dates, dtype = float)
    return pd.DataFrame({"Open":close.shift(1).fillna(close.iloc[0]), "Close": close})  # open = previous close


def make_random_prices(n=500):
    rng = np.random.default_rng(0)                          # seed 0: same prices every run
    return make_prices(100 * (1 + rng.normal(0, 0.02, size=n)).cumprod())


def run_table(models, prices, start, end, cost_rate, n_jobs=1):
    """What the sweep stage does, for a test: every model -> one table"""
    job = partial(run_model, prices=prices, start=start, end=end, cost_rate=cost_rate)
    return pd.DataFrame(run_parallel(job, models, n_jobs))


def test_expand_range_includes_last_value():
    assert list(expand_range(2, 5, 1)) == [2, 3, 4, 5]


def test_sma_sweep_matches_hand_example():
    prices = make_prices([100, 80, 100, 120, 114, 102.6])
    table = run_table(make_sma_models([1, 2], [2, 3]), prices, "2020-01-03", "2020-01-06", 0.001)

    assert table[["fast", "slow"]].values.tolist() == [[1, 2], [1, 3], [2, 3]]      # (2, 2) skipped
    assert table["cum_gross"].tolist() == pytest.approx([0.14, 0.026, -0.145])
    assert table["cum_net"].tolist() == pytest.approx([0.13791095, 0.025145, -0.1459])
    assert table["buys_sells"].tolist() == [2, 1, 1]
    assert table["round_trips"].tolist() == [1, 1, 1]
    assert table["time_invested"].tolist() == pytest.approx([0.5, 0.75, 0.5])


def check_row(row, strategy, prices, start, end):
    """The sweep's row must equal one normal run of the engine"""
    signal = strategy.generate_signals(prices)
    expected = summarize(run_backtest(prices.loc[start:end], signal.loc[start:end], 0.0015))
    assert expected["round_trips"] > 0                      # it trades, so the test is not empty
    assert row[list(expected)].to_dict() == pytest.approx(expected)


def test_sma_sweep_row_equals_single_run():
    prices = make_random_prices()
    table = run_table(make_sma_models([19, 20, 21], [49, 50, 51]), prices, "2020-04-10", "2021-05-14", 0.0015)
    assert len(table) == 9                                  # 3 x 3
    row = table[(table["fast"] == 20) & (table["slow"] == 50)].iloc[0]
    check_row(row, SMACrossover(20, 50), prices, "2020-04-10", "2021-05-14")


def test_rsi_sweep_row_equals_single_run():
    prices = make_random_prices()
    table = run_table(make_rsi_models([13, 14], [29, 30], [70, 71]), prices, "2020-04-10", "2021-05-14", 0.0015)
    assert len(table) == 8                                  # 2 x 2 x 2
    row = table[(table["period"] == 14) & (table["buy_below"] == 30) & (table["sell_above"] == 70)].iloc[0]
    check_row(row, RSIStrategy(14, 30, 70), prices, "2020-04-10", "2021-05-14")


def test_two_processes_give_the_same_table_as_one():
    prices = make_random_prices()
    models = make_sma_models([19, 20, 21], [49, 50, 51])
    one = run_table(models, prices, "2020-04-10", "2021-05-14", 0.0015, n_jobs=1)
    two = run_table(models, prices, "2020-04-10", "2021-05-14", 0.0015, n_jobs=2)
    pd.testing.assert_frame_equal(one, two)             # same numbers, same row order


def test_setting_yaml_gives_the_planned_number_of_models():
    sweep = load_config()["sweep"]
    sma, rsi = sweep["sma"], sweep["rsi"]
    assert len(make_sma_models(expand_range(*sma["fast"]), expand_range(*sma["slow"]))) == 14751
    assert len(make_rsi_models(expand_range(*rsi["period"]),
                               expand_range(*rsi["buy_below"]),
                               expand_range(*rsi["sell_above"]))) == 27869


def test_setting_yaml_gives_the_planned_number_of_models():
    sweep = load_config()["sweep"]
    fasts, slows = expand_range(*sweep["sma"]["fast"]), expand_range(*sweep["sma"]["slow"])
    assert sum(fast < slow for fast in fasts for slow in slows) == 14751        # True counts as 1

    rsi = sweep["rsi"]
    sizes = [len(expand_range(*rsi[key])) for key in ["period", "buy_below", "sell_above"]]
    assert sizes == [29, 31, 31]                                                # 29 x 31 x 31 = 27,869


def test_save_sweep_writes_one_row_per_model(tmp_path):
    table = pd.DataFrame({"fast": [1, 1], "slow": [2, 3], "sharpe_net": [0.5, 0.25]})
    path = save_sweep(table, "sma_1d", folder=tmp_path)                         # tmp_path: temporary folder from pytest
    assert path == tmp_path/"sweeps"/"sma_1d.csv"
    pd.testing.assert_frame_equal(pd.read_csv(path), table)                     # reads back the same table


def make_table():
    return pd.DataFrame({
        "fast": [2,2,2,3,3,4],
        "slow": [3,4,5,4,5,5],
        "round_trips": [900, 300, 100, 200, 50, 2],
        "sharpe_net": [-6.0, -0.6, 0.3, 0.6, 1.2, 1.8]
    })


def test_drop_rare_models_blanks_sharpe_but_keeps_the_row():
    table = drop_rare_models(make_table(), 15)              #drop all models whose round_trips < 15
    assert len(table) == 6
    np.testing.assert_array_equal(table["sharpe_net"], [-6.0, -0.6, 0.3, 0.6, 1.2, np.nan])


def test_to_matrix_matches_hand_example():
    matrix = to_matrix(drop_rare_models(make_table(), 15), "fast", "slow")
    assert matrix.index.tolist() == [2, 3, 4]                       # rows = fast
    assert matrix.columns.tolist() == [3, 4, 5]                     # columns = slow
    np.testing.assert_array_equal(matrix, [[-6.0,   -0.6,   0.3],
                                           [np.nan,  0.6,   1.2],
                                           [np.nan, np.nan, np.nan]])
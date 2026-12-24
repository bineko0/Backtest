import numpy as np
import pandas as pd
import pytest

from rolling import make_chunks, make_rounds, run_model_chunks
from run import run_round
from strategies import SMACrossover
from sweep import make_sma_models
from test_rolling import make_prices          

RANGES = {"fast": [2, 7, 1], "slow": [10, 17, 1]}
SETTINGS = {"top_share": 1, "k_range": [2, 2], "ps_threshold": 0, "ps_splits": 3, "min_cluster_size": 5,
            "n_models": 3, "min_avg_corr": 0.1, "oos_min_sharpe": 0, "oos_min_ratio": 0.5}


def make_round_inputs(closes=None):
    """48 SMA models on 3 chunks of 400 daily bars: the Step 18 table, the chunks and the prices"""
    if closes is None:
        rng = np.random.default_rng(1)
        closes = 100 * (1 + rng.normal(0.003, 0.01, size=1200)).cumprod()             # rising: +0.3% a day on average
    prices = make_prices(closes)
    chunks = make_chunks(prices.index, 400)
    models = make_sma_models(range(2, 8), range(10, 18))
    table = pd.DataFrame([row for m in models for row in run_model_chunks(m, prices, chunks, 0.0015, n_blocks=4)])
    return table, chunks, prices


def test_choose_round_on_rising_prices_gives_a_weighted_set_that_passes():
    table, chunks, prices = make_round_inputs()
    round_ = make_rounds(len(chunks))[0]                                                # the only round: IS 1, OOS 2, live 3
    row, set_rows = run_round(table, round_, chunks, prices, SMACrossover, RANGES, 0.0015, SETTINGS,
                                 min_round_trips=1)
    assert row["k"] == 2
    assert (row["is_start"], row["oos_start"], row["live_start"]) == (chunks[0][0], chunks[1][0], chunks[2][0])
    assert len(set_rows) == 3
    assert sum(r["weight"] for r in set_rows) == pytest.approx(1)
    assert row["is_sharpe"] > 0 and row["passed"]


def bar_returns():
    """1 + each bar's return: the rising prices of the example above, before cumprod"""
    rng = np.random.default_rng(1)
    return 1 + rng.normal(0.003, 0.01, size=1200)


def run_on(returns):
    """The one round of the example, on prices built from these returns"""
    table, chunks, prices = make_round_inputs(100 * returns.cumprod())
    round_ = make_rounds(len(chunks))[0]
    return run_round(table, round_, chunks, prices, SMACrossover, RANGES, 0.0015, SETTINGS,
                     min_round_trips=1)


def test_changing_the_live_chunk_changes_nothing():
    before = run_on(bar_returns())
    returns = bar_returns()
    returns[800:] -= 0.006                       # live chunk (bars 800-1199) now falls
    assert run_on(returns) == before             # same round row, same set rows


def test_changing_the_oos_chunk_can_flip_passed_but_never_the_set():
    before_row, before_set = run_on(bar_returns())
    returns = bar_returns()
    returns[400:800] -= 0.006                    # OOS chunk (bars 400-799) now falls
    row, set_rows = run_on(returns)
    assert set_rows == before_set                # same models, IS Sharpes and weights
    oos_keys = ["oos_sharpe", "oos_is_ratio", "passed"]
    same = lambda r: {k: v for k, v in r.items() if k not in oos_keys}
    assert same(row) == same(before_row)         # dates, k, cluster stats, IS Sharpe: unchanged
    assert before_row["passed"] and not row["passed"]    # 4.47 -> -3.44: the OOS chunk does matter
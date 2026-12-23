import numpy as np
import pandas as pd
import pytest

from engine import run_backtest
from metrics import summarize
from rolling import make_chunks, make_rounds, run_model_chunks
from strategies import BuyAndHold, SMACrossover


def hourly_index(n):
    """n hourly bars from 2024-01-01 00:00 UTC, like prices.index"""
    return pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")


def test_25_bars_give_2_chunks_and_0_rounds():
    idx = hourly_index(25)                                                      # [...]
    chunks = make_chunks(idx, 10)                                               # [(5,14) , (15, 24)]
    assert chunks == [(idx[5], idx[14]), (idx[15], idx[24])]                    # bars 0-4 unused
    assert chunks[0] == (pd.Timestamp("2024-01-01 05:00", tz="UTC"),
                         pd.Timestamp("2024-01-01 14:00", tz="UTC"))            # times, not positions
    assert make_rounds(len(chunks)) == []                                       # one round needs 3 chunks


def test_35_bars_give_3_chunks_and_1_round():
    idx = hourly_index(35)
    chunks = make_chunks(idx, 10)
    assert chunks == [(idx[5], idx[14]), (idx[15], idx[24]), (idx[25], idx[34])]
    assert make_rounds(len(chunks)) == [{"round": 1, "is": 1, "oos": 2, "live": 3}]


def test_fewer_bars_than_size_give_no_chunks():
    assert make_chunks(hourly_index(8), 10) == []                             # n = 8 // 10 = 0


@pytest.mark.parametrize("n_bars, size", [(25, 10), (35, 10), (30_000, 10_000), (56_280, 10_000), (225_120, 10_000)])
def test_chunks_have_size_bars_no_gap_no_overlap_and_end_on_last_bar(n_bars, size):
    idx = hourly_index(n_bars)
    pos = pd.Series(range(n_bars), index=idx)                     # value = position of each bar: 0, 1, 2, ...
    chunks = make_chunks(idx, size)
    assert len(chunks) == n_bars // size                          # every full chunk is there
    for start, end in chunks:
        assert len(pos.loc[start:end]) == size                    # exactly size bars, cut the way Step 18 will
    for (_, end), (next_start, _) in zip(chunks, chunks[1:]):
        assert pos[next_start] == pos[end] + 1                    # next chunk starts on the very next bar
    assert chunks[-1][1] == idx[-1]                               # last chunk ends on the last bar


def make_prices(closes):
    """Daily bars from 2020-01-01; open = previous close, so a flat close means no move at all"""
    dates = pd.date_range("2020-01-01", periods=len(closes), freq="D", tz="UTC")
    close = pd.Series(closes, index=dates, dtype=float)
    return pd.DataFrame({"Open": close.shift(1).fillna(close.iloc[0]), "Close": close})


def make_random_prices(n=500):
    rng = np.random.default_rng(0)                                          # seed 0: same prices every run
    return make_prices(100 * (1 + rng.normal(0, 0.02, size=n)).cumprod())   # create random price


def test_chunk_row_equals_run_backtest_on_that_chunk_alone():
    prices = make_random_prices()                                       # 500 daily bars
    chunks = make_chunks(prices.index, 150)                             # bars 50-199, 200-349, 350-499
    rows = run_model_chunks(SMACrossover(20, 50), prices, chunks, 0.0015, n_blocks=4)
    assert [row["chunk"] for row in rows] == [1, 2, 3]

    start, end = chunks[1]                                              # chunk 2
    signal = SMACrossover(20, 50).generate_signals(prices)              # full history, like the sweep
    expected = summarize(run_backtest(prices.loc[start:end], signal.loc[start:end], 0.0015))
    assert expected["round_trips"] > 0                                  # it trades, so the test is not empty
    assert (rows[1]["fast"], rows[1]["slow"]) == (20, 50)
    assert {key: rows[1][key] for key in expected} == pytest.approx(expected)


def test_block_sharpes_show_when_the_money_was_made():
    closes = [100 * 1.01**k for k in range(10)] + [100 * 1.01**9] * 30  # 40 days: first 10 increase 1% daily, later 30 flat
    prices = make_prices(closes)
    chunks = make_chunks(prices.index, 40)                              # one chunk: all 40 days
    row = run_model_chunks(BuyAndHold(), prices, chunks, 0.0015, n_blocks=4)[0]
    assert row["sharpe_net_b1"] > 0                                     # block 1 = days 0-9: rising
    for b in [2, 3, 4]:
        assert np.isnan(row[f"sharpe_net_b{b}"])                        # flat price, no risk: NaN


def test_changing_the_last_chunk_does_not_change_earlier_rows():
    prices = make_random_prices()
    chunks = make_chunks(prices.index, 150)                             # 3 chunks: 50-199, 200-349, 350-499
    
    changed = prices.copy()
    changed.iloc[400:] *= 2                                             # bars 400-499: inside chunk 3 only
    
    before = run_model_chunks(SMACrossover(20, 50), prices, chunks, 0.0015, n_blocks=4)
    after = run_model_chunks(SMACrossover(20, 50), changed, chunks, 0.0015, n_blocks=4)
    
    pd.testing.assert_frame_equal(pd.DataFrame(after[:2]), pd.DataFrame(before[:2]))   # chunks 1-2: same
    assert after[2]["cum_net"] != before[2]["cum_net"]                  # chunk 3 did change



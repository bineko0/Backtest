import pandas as pd
import pytest 

from rolling import make_chunks, make_rounds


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
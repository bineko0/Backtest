import pandas as pd
import pytest

import data_loader


def make_prices():
    """4 hourly bars: 00:00, 01:00, 02:00, 03:00"""
    times = pd.date_range("2020-01-01", periods=4, freq="h", name="open_time")
    closes = [100.0, 110.0, 121.0, 108.9]
    return pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes, "volume": 5.0}, index=times)


def write_binance_file(folder, name, days):
    """Write a raw Binance file (12 columns, no header) with one daily bar per day"""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for day in days:
        open_time = int(pd.Timestamp(day).timestamp() * 1000)               #milliseconds
        close_time = open_time + 86_400_000 - 1                             #1 ms before the next day
        lines.append(f"{open_time},100,120,90,110,5,{close_time},0,0,0,0,0")
    (folder / name).write_text("\n".join(lines))


#Coin filter
def test_filter_keeps_only_normal_usdt_pairs():
    """check non-USDT pairs and leveraged tokens are removed"""
    tickers = ["BTCUSDT", "ETHBTC", "BTCUPUSDT", "BTCDOWNUSDT"]
    assert data_loader.filter_usdt_tickers(tickers) == ["BTCUSDT"]


#Timestamps
def test_ms_and_us_timestamps_give_same_time():
    """check 13 digits is read as ms and 16 digits as us"""
    expected = pd.Timestamp("2020-01-01")
    assert data_loader.convert_timestamp(1577836800000) == expected
    assert data_loader.convert_timestamp(1577836800000000) == expected


def test_invalid_timestamp_raises():
    """check any other number of digits will fail"""
    with pytest.raises(ValueError, match="Invalid timestamp"):
        data_loader.convert_timestamp(12345)


#Join the files
def test_join_removes_duplicates_and_sorts(tmp_path, monkeypatch):
    """check daily and monthly files become one sorted table"""
    monkeypatch.setattr(data_loader, "DATA_DIR", tmp_path)
    write_binance_file(tmp_path / "spot/daily/klines/BTCUSDT/1d", "daily.csv", ["2020-01-02", "2020-01-03"])
    write_binance_file(tmp_path / "spot/monthly/klines/BTCUSDT/1d", "monthly.csv", ["2020-01-01", "2020-01-02"])

    data = data_loader.process_csv_files("BTCUSDT", "1d")
    days = data["open_time"].dt.strftime("%Y-%m-%d").tolist()
    assert days == ["2020-01-01", "2020-01-02", "2020-01-03"]               #Jan 2 is in both files, kept once


#Clean
def test_clean_returns_full_day_in_utc():
    """check the whole last day is included and times are UTC"""
    data = data_loader.clean_prices(make_prices(), "2020-01-01", "2020-01-01")
    assert len(data) == 24                                                  #24 hours in 1 day
    assert str(data.index.tz) == "UTC"


def test_clean_fills_missing_bar_with_last_close():
    """check a missing bar is flat at the last close with no volume"""
    prices = make_prices()
    prices = prices.drop(prices.index[1])                                   #remove 01:00
    data = data_loader.clean_prices(prices, "2020-01-01", "2020-01-01")
    assert data.iloc[1].tolist() == [100.0, 100.0, 100.0, 100.0, 0.0]       #100 is the close at 00:00


def test_clean_never_uses_future_price():
    """check a missing first bar stays empty"""
    prices = make_prices()
    prices = prices.drop(prices.index[0])                                   #remove 00:00, no past price to use
    data = data_loader.clean_prices(prices, "2020-01-01", "2020-01-01")
    assert pd.isna(data["Close"].iloc[0])


def test_clean_drops_off_round_bar():
    """check a bar at 01:30 is removed from hourly data"""
    prices = make_prices()
    prices.loc[pd.Timestamp("2020-01-01 01:30")] = 999.0
    data = data_loader.clean_prices(prices, "2020-01-01", "2020-01-01")
    assert len(data) == 24
    assert 999.0 not in data["Close"].tolist()


#Load price
def test_second_load_uses_saved_file(tmp_path, monkeypatch):
    """check the second load reads the saved file instead of downloading"""
    calls = []

    def fake_download(ticker, *args):                                       #no internet: write a small file instead
        calls.append(ticker)
        write_binance_file(tmp_path / "spot/daily/klines/BTCUSDT/1d", "daily.csv", ["2020-01-01", "2020-01-02"])

    monkeypatch.setattr(data_loader, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "download_ticker", fake_download)

    first = data_loader.load_prices("BTCUSDT", "2020-01-01", "2020-01-02", "1d")
    second = data_loader.load_prices("BTCUSDT", "2020-01-01", "2020-01-02", "1d")
    assert len(calls) == 1                                                  #downloaded only once
    assert first["Close"].tolist() == [110.0, 110.0]
    pd.testing.assert_frame_equal(first, second)


def test_load_raises_if_days_are_missing(tmp_path, monkeypatch):
    """check data that stops before date_end will fail"""
    def fake_download(*args):
        write_binance_file(tmp_path / "spot/daily/klines/BTCUSDT/1d", "daily.csv", ["2020-01-01", "2020-01-02"])

    monkeypatch.setattr(data_loader, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "download_ticker", fake_download)

    with pytest.raises(ValueError, match="does not cover"):
        data_loader.load_prices("BTCUSDT", "2020-01-01", "2020-01-05", "1d")

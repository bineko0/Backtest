import pandas as pd
import pytest

import data_loader


def make_prices():
    dates = pd.date_range("2020-01-01", periods=4, name="Date")
    return pd.DataFrame({"Close": [100.0, 110.0, 121.0, 108.9]}, index=dates)


def test_good_data_passes_and_is_utc():
    """check good data will pass"""
    result = data_loader.validate_prices(make_prices())
    assert len(result) == 4
    assert str(result.index.tz) == "UTC"


def test_duplicate_dates_raise():
    """check duplicate date will fail"""
    df = make_prices()
    df = pd.concat([df, df.iloc[[0]]])      #add day 1 again
    with pytest.raises(ValueError, match="Duplicate dates"):
        data_loader.validate_prices(df)


def test_unsorted_dates_raise():
    """check unsorted dates will fail"""
    df = make_prices().iloc[::-1]           #reverse the order
    with pytest.raises(ValueError, match="not sorted"):
        data_loader.validate_prices(df)


def test_missing_day_raises():
    """check missing day will fail"""
    df = make_prices()
    with pytest.raises(ValueError, match="missing days"):
        data_loader.validate_prices(df.drop(df.index[1]))


def test_missing_value_raises():
    """check missing value will fail"""
    df = make_prices()
    df.iloc[1, 0] = float("nan")            #remove the price on day 2
    with pytest.raises(ValueError, match="Missing values"):
        data_loader.validate_prices(df)


def test_non_positive_price_raises():
    """check zero or negative price will fail"""
    df = make_prices()
    df.iloc[1, 0] = -1
    with pytest.raises(ValueError, match="must be positive"):
        data_loader.validate_prices(df)


def test_second_load_uses_cache(tmp_path, monkeypatch):
    """Check cache and refresh logic of load_price""" 
    calls = []

    def fake_download(ticker, start, end):
        calls.append(ticker)
        dates = pd.date_range("2020-01-01", periods=3, name="Date")
        return pd.DataFrame({"Close": [100.5, 110.25, 121.0]}, index=dates)

    monkeypatch.setattr(data_loader, "download_prices", fake_download)
    args = ("BTC-USD", "2020-01-01", "2020-01-04")

    first = data_loader.load_prices(*args, data_dir=tmp_path)
    second = data_loader.load_prices(*args, data_dir=tmp_path)
    assert len(calls) == 1                                                  #check cache: use the existing file => count = 1
    pd.testing.assert_frame_equal(first, second)

    data_loader.load_prices(*args, data_dir=tmp_path, refresh=True)
    assert len(calls) == 2                                                  #check refresh: ignore saved file => count = 2

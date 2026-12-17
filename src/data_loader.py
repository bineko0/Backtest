from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent/"data"


def download_prices(ticker, start, end):
    """Download prices from yfinance"""
    df = yf.download(
        ticker,
        start=start,
        end=end,                            #end date is excluded
        interval="1d",
        auto_adjust=True,                   #adjust prices for splits and dividens (though Bitcoins has niether)
        multi_level_index=False,
    )
    if df.empty:
        raise ValueError(f"No data for {ticker} from {start} to {end}")
    return df[["Open", "High", "Low", "Close", "Volume"]]


def validate_prices(df):
    """Return a UTC-labelled copy of df, or raise ValueError if the data is bad."""
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")               #timezone normalize 

    if not df.index.is_unique:                              #check unique date
        raise ValueError("Duplicate dates")
    
    if not df.index.is_monotonic_increasing:                #check sorted days
        raise ValueError("Dates are not sorted")

    all_days = pd.date_range(df.index[0], df.index[-1], freq="D")
    missing_days = all_days.difference(df.index)            #check missing day
    if len(missing_days) > 0:
        raise ValueError(f"{len(missing_days)} missing days, first: {missing_days[0].date()}")

    missing_values = df.isna().sum()
    if missing_values.sum() > 0:                            #check missing value
        raise ValueError(f"Missing values per column:\n{missing_values}")

    price_columns = df.columns.drop("Volume", errors="ignore")
    if not (df[price_columns] > 0).all().all():             #check positive value
        raise ValueError("Prices must be positive")
    return df


def load_prices(ticker, start, end, data_dir=DATA_DIR, refresh=False):
    """Return prices from the cache file, downloading them only if needed."""
    path = Path(data_dir) / f"{ticker}_{start}_{end}.csv"
    if refresh or not path.exists():                        #if want to refresh or have empty file                     
        df = download_prices(ticker, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)      #ensure path exists
        df.to_csv(path)
    df = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    return validate_prices(df)


if __name__ == "__main__":
    df = load_prices("BTC-USD", "2015-01-01", "2025-01-01")
    print(df.shape)
    print(df.tail())
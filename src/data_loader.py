
#1: Imports and data folder
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from binance_historical_data import BinanceDataDumper

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


#2: Downloader and coin tools
def create_data_dumper(market_type="spot",data_frequency="1h"):
    return BinanceDataDumper(
        path_dir_where_to_dump=str(DATA_DIR),
        asset_class=market_type,
        data_type="klines",
        data_frequency=data_frequency,
    )


def get_list_all_trading_pairs(market_type="spot"):
    data_dumper = create_data_dumper(market_type)
    return data_dumper.get_list_all_trading_pairs()                 #existed of BinaceDataDumper


def find_first_data_date(ticker, market_type="spot"):
    data_dumper = create_data_dumper(market_type)
    return data_dumper.get_min_start_date_for_ticker(ticker)


def filter_usdt_tickers(tickers):
    exclude_keywords = ["UPUSDT", "DOWNUSDT", "BEARUSDT", "BULLUSDT"]
    return [ticker for ticker in tickers if ticker.endswith("USDT") and not any(ex in ticker for ex in exclude_keywords)]


#3: Timestamps
def detect_timestamp_unit(timestamp):
    num_digits = len(str(timestamp))
    if num_digits == 13:
        return 'ms'
    elif num_digits == 16:
        return 'us'
    else:
        raise ValueError(f"Invalid timestamp: {timestamp}")


def convert_timestamp(timestamp):
    unit = detect_timestamp_unit(timestamp)
    return pd.to_datetime(timestamp, unit=unit, errors='coerce')


#4: Download
def download_ticker(ticker, date_start, date_end, data_frequency="1h", market_type ="spot"):
    data_dumper = create_data_dumper(market_type, data_frequency)

    date_start = datetime.strptime(date_start, "%Y-%m-%d").date()
    date_end = datetime.strptime(date_end, "%Y-%m-%d").date()

    data_dumper.dump_data(                                          #here start download
        tickers=[ticker],
        date_start=date_start,
        date_end=date_end,
        is_to_update_existing=False,
    )


#5: Read the files
def read_csv_file(file_path):                       #input file path => return DataFrame
    df = pd.read_csv(file_path, header=None)
    df.columns = [
        "open_time", "Open", "High", "Low", "Close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore"
    ]
    df['open_time'] = df['open_time'].apply(convert_timestamp)
    df['close_time'] = df['close_time'].apply(convert_timestamp)
    return df


def get_csv_files(directory):                       #input directory => return list of file path
    try:
        if not os.path.exists(directory):
            print(f"Warning: Folder not exist: {directory}")
            return []
        return [os.path.join(directory,f) for f in os.listdir(directory) if f.endswith('.csv')]
    except Exception as e:
        print(f"Error reading folder {directory}: {str(e)}")
        return []


#6: Join the files
def process_csv_files(ticker, data_frequency="1h", market_type="spot"):
    base_path = f"{market_type}"

    daily_path = os.path.join(DATA_DIR, f"{base_path}/daily/klines/{ticker}/{data_frequency}")
    monthly_path = os.path.join(DATA_DIR, f"{base_path}/monthly/klines/{ticker}/{data_frequency}")

    daily_files = get_csv_files(daily_path)
    monthly_files = get_csv_files(monthly_path)

    all_files = daily_files + monthly_files

    if not all_files:
        print(f"No CSV files for {ticker} ({market_type})")
        return None

    data = pd.concat([read_csv_file(file) for file in all_files], ignore_index=True)
    data = data.drop_duplicates(subset='open_time')
    data = data.sort_values(by='open_time')

    return data


#7: Clean
def clean_prices(data, date_start, date_end, data_frequency="1h"):
    """Label times as UTC and return exactly one bar per round time"""
    data = data.tz_localize("UTC")
    end = pd.Timestamp(date_end) + pd.Timedelta(days=1)             #so the whole last day is included
    step = pd.Timedelta(data_frequency.replace("d", "D"))           #pandas writes a day as "D"
    times = pd.date_range(date_start, end, freq=step, tz="UTC", inclusive="left", name="open_time")

    off_round = (~data.index.isin(times)).sum()
    print(f"{data_frequency}: received {len(data)} of {len(times)} bars, {off_round} off round times")

    data = data.reindex(times)                                      #missing bar => NaN, off-round bar => dropped
    data["Close"] = data["Close"].ffill()                           #only past prices, never bfill
    for column in ["Open", "High", "Low"]:
        data[column] = data[column].fillna(data["Close"])           #filled bar is flat at the last close
    data["volume"] = data["volume"].fillna(0)                       #nothing traded
    return data


#8: Load price
def load_prices(ticker, date_start, date_end, data_frequency="1h", market_type="spot"):
    file_path = DATA_DIR / f"{ticker}_{market_type}_{data_frequency}_{date_start}_{date_end}.csv"
    if file_path.exists():                          #already saved => no download, no internet
        data = pd.read_csv(file_path, index_col='open_time', parse_dates=['open_time'], date_format='ISO8601')
        return clean_prices(data, date_start, date_end, data_frequency)

    download_ticker(ticker, date_start, date_end, data_frequency, market_type)
    data = process_csv_files(ticker, data_frequency, market_type)
    data = data.set_index('open_time').loc[date_start:date_end]
    data = data[['Open','High','Low','Close','volume']]

    if data.empty or str(data.index[0].date()) != date_start or str(data.index[-1].date()) != date_end:
        raise ValueError(f"Data does not cover {date_start} to {date_end}")
    data.to_csv(file_path)                          #save raw data, clean it on every load
    return clean_prices(data, date_start, date_end, data_frequency)


if __name__ == "__main__":
    data = load_prices("BTCUSDT", "2018-01-01", "2024-12-31","1h")
    print(data)
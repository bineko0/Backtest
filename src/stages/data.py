"""Stage: download (first time) or read from cache the prices"""
from data_loader import load_prices


def run(cfg):
    data = load_prices(**cfg["data"])           #** upack dict into keyword arguments

    d = cfg["data"]
    first, last = data.index[0], data.index[-1]
    print(f"{d['ticker']} {d['data_frequency']}: {len(data)} bars, "
          f"{first:%Y-%m-%d %H:%M} -> {last:%Y-%m-%d %H:%M}")

# Backtest: RSI and SMA Crossover Trading Strategies

Status as of **18 Dec 2026 (Day 3 of 10)**. Full plan: [PLAN.md](PLAN.md). Daily notes: [logs/LOG.md](logs/LOG.md).

## 1. Overview

### What this project is

A simple backtest engine that tests two basic trading strategies on Bitcoin and compares them with Buy & Hold:

- **SMA Crossover** (trend following): hold while the fast moving average is above the slow one.
- **RSI** (mean reversion): buy when RSI falls below a low threshold, hold until it rises above a high threshold.

| Setting | Value |
|---|---|
| Asset | BTCUSDT spot, from Binance |
| Period | 2018-01-01 to 2024-12-31 (warm-up, train and test periods are set out in [PLAN.md](PLAN.md)) |
| Timeframes | `15m`, `30m`, `1h`, `4h`, `1d` |
| Direction | Long or flat (signal 1 or 0), no short selling |
| Costs | 15 bps per side (fee 10, half-spread 1, slippage 4) |

The end goal is a parameter search: 70 SMA models and 27 RSI models, one best model of each chosen on the train period, then checked once on the test period.

### Workflow

```
1. Data loader  ->  download BTCUSDT bars from Binance, clean them, cache them
2. Strategies   ->  turn prices into a signal (0 or 1) at the close of each bar
3. Engine       ->  position = signal shifted by one bar, then gross and net returns
4. Metrics      ->  cumulative return, Sharpe, max drawdown, compared with Buy & Hold
```

Strategies return the raw signal. Only the engine shifts it, so a trade is filled at the next bar's open, which avoids lookahead bias.

## 2. Progress

| Part | File | Status |
|---|---|---|
| Data loader | [src/data_loader.py](src/data_loader.py) | Done, tested |
| SMA Crossover, Buy & Hold | [src/strategies.py](src/strategies.py) | Done, tested |
| RSI | [src/strategies.py](src/strategies.py) | Coded, **no tests yet**, results under review |
| Signal plots | [src/plotting.py](src/plotting.py) | SMA chart done, RSI chart mostly done |
| Engine, costs, metrics | `src/_engine.py`, `src/_costs.py`, `src/_metrics.py` | Not started (empty files) |
| Parameter search, notebooks | | Not started |

Tests: **13 pass** (10 for the data loader, 3 for the strategies).

## 3. Implemented in detail

### 3.1 Data loader

`load_prices(ticker, date_start, date_end, data_frequency, market_type)` returns a table of `Open`, `High`, `Low`, `Close`, `volume` with one row per bar.

- **Download:** gets the monthly and daily Binance files through `binance-historical-data`. Both dates are included.
- **Timestamps:** Binance uses milliseconds up to 2024 and microseconds from 2025. The loader detects the unit from the number of digits.
- **Join:** combines all files, removes duplicate bars and sorts by time.
- **Check:** stops with an error if the data does not cover the first and last day.
- **Cache:** saves one CSV per ticker, market, timeframe and period in `data/` (ignored by Git). Later runs read it and need no internet.
- **Clean** (on every load):
  - Times are labelled UTC, by bar **open** time.
  - Reports missing bars and bars that start at odd times (such as 09:28:14), then drops the odd ones.
  - Fills missing bars with the last known close (`ffill`): open, high, low and close all equal it, and volume is 0. It never uses `bfill`, which would copy future prices into the past.

All five timeframes are downloaded. Bars received for 2018-2024:

| Timeframe | Expected | Received | Off round times |
|---|---|---|---|
| `15m` | 245,472 | 244,942 | 81 |
| `30m` | 122,736 | 122,477 | 85 |
| `1h` | 61,368 | 61,248 | 43 |
| `4h` | 15,342 | 15,326 | 0 |
| `1d` | 2,557 | 2,557 | 0 |

The largest gap is the Binance outage of 8-9 February 2018. It falls in the warm-up period, so it is never scored.

### 3.2 Strategies

Every strategy has `generate_signals(prices)`, which returns 0 or 1 for each bar, decided after that bar closes. Strategies only see bars and never mention the timeframe.

**SMA Crossover**: 3 parameters

| Parameter | Meaning | Default |
|---|---|---|
| `data_frequency` | Timeframe of the bars (chosen in the loader) | `1h` |
| `fast` | Bars in the fast average | 20 |
| `slow` | Bars in the slow average | 50 |

- Signal is 1 when SMA(fast) > SMA(slow), otherwise 0. The first `slow - 1` bars are 0.
- Raises `ValueError` unless `0 < fast < slow`.
- On `1h`, SMA 20/50 gives about 210 signals per year (only 7-8 on `1d`, which is why the data moved from Yahoo Finance to Binance).

**RSI**: 3 parameters

| Parameter | Meaning | Default |
|---|---|---|
| `period` | Bars used to average gains and losses (Wilder smoothing) | 14 |
| `buy_below` | Buy when RSI falls below this | 30 |
| `sell_above` | Sell when RSI rises above this | 70 |

- Signal is 1 below `buy_below`, 0 above `sell_above`, and keeps its previous value in between. Before the first buy it is 0.
- With the defaults it gives few signals: about 63 per year on `1h` and 3 per year on `1d`.

**Buy & Hold**: always 1, used as the benchmark.

### 3.3 Signal plots

[src/plotting.py](src/plotting.py) draws a candlestick chart with buy and sell markers where the signal changes. The SMA chart also shows both averages. Signals are computed on the full history first, then cut to the period shown.

## 4. Next steps

1. **RSI:** write tests and work out why some signals on the chart look counter-intuitive.
2. **Checkpoint B:** no-lookahead test (signals from the first 500 rows equal the first 500 signals of the full data).
3. **Engine** (Day 5): position, gross and net returns, costs.
4. Trades list and metrics, then plots, parameter search and notebooks (Days 6-9).

## 5. Project structure

```
src/
  data_loader.py   download, clean and cache Binance data
  strategies.py    Strategy base class, BuyAndHold, SMACrossover, RSIStrategy
  plotting.py      candlestick charts with signals
  _engine.py       (empty) backtest engine
  _costs.py        (empty) cost model
  _metrics.py      (empty) performance metrics
tests/             test_data_loader.py, test_strategies.py
data/              cached price files (not in Git)
notebooks/         (empty) SMA and RSI notebooks
reports/           (empty) charts and search results
logs/LOG.md        daily log
PLAN.md            full plan, decisions and timeline
```

## 6. Setup and run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest                       # run the tests (no internet needed)
python src/data_loader.py    # download and load BTCUSDT 1h, 2018-2024
python src/plotting.py       # show the RSI signal chart
```

The first data download takes a while. After that, the data is read from `data/`.

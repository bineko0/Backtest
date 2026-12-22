# Backtest: RSI and SMA Crossover on Bitcoin

Tests two simple strategies on BTCUSDT and compares them with Buy & Hold, gross and net of costs.

- **SMA Crossover** (trend following): hold while SMA(fast) > SMA(slow).
- **RSI** (mean reversion): buy when RSI < buy_below, hold until RSI > sell_above.
- **Buy & Hold**: always hold. This is the benchmark.

This branch (`local`) is for **Case 2**, rolling optimization. **Case 1** (parameters chosen once on train, one run on test) is complete on `main` and on the branch `Finish-Choose-Once`, with its search, heatmaps, chosen models and final result.

## 1. Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest                          # 51 tests, no internet needed
```

## 2. How to run

`main.py` is the only file you run. All parameters are in [setting.yaml](setting.yaml).

```powershell
python main.py data                        # download (first time) or read cached prices
python main.py backtest                    # run the strategy, save result + trades CSVs
python main.py plot                        # candlestick chart with buy/sell signals
python main.py all                         # data, backtest, plot in order

# change any setting for one run with --set section.key=value
python main.py backtest --set strategy=rsi --set data.data_frequency=1d
python main.py backtest --set engine.shift=0        # lookahead demo (wrong on purpose)
python main.py plot --set plot.window=2021 --set plot.show=false
```

The first download takes a while. After that, prices are read from `data/`.

## 3. How it flows

```
python main.py backtest --set strategy=rsi
 │
 ├─ config.load_config()            setting.yaml + --set overrides  ->  cfg (a dict)
 │
 └─ stages/backtest.run(cfg)
      ├─ data_loader.load_prices(**cfg["data"])            ->  prices (full history)
      ├─ strategies.make_strategy(cfg).generate_signals()  ->  signal
      ├─ cut prices and signal to cfg["periods"][cfg["run_period"]]
      ├─ engine.run_backtest(prices, signal, cost, shift)  ->  result (position, gross, net, equity)
      ├─ engine.extract_trades(prices, result)             ->  trades
      └─ save.save_to_csv(...)                             ->  reports/results/, reports/trades/
```

| Stage | Calls | Output |
|---|---|---|
| `data` | `load_prices` | prints the number of bars |
| `backtest` | `load_prices` → strategy → `run_backtest` → `extract_trades` → `save_to_csv` | `reports/results/`, `reports/trades/` |
| `plot` | `load_prices` → strategy → `plot_ohlc`, `add_signals` (+ SMA lines or RSI panel) | screen, or `reports/figures/` |

Two rules:
- Modules in `src/` only define functions and classes. Stages are the only code that runs things.
- Stages read every value from `cfg`. YAML keys match the argument names, so `SMACrossover(**cfg["sma"])` works directly.

## 4. Project Structure

```
main.py              entry point: picks stages, applies --set
setting.yaml         all parameters
src/
  config.py          load_config(), apply_override()
  data_loader.py     download from Binance, cache, clean
  strategies.py      BuyAndHold, SMACrossover, RSIStrategy, make_strategy()
  costs.py           CostModel: fee + half-spread + slippage
  engine.py          signal -> position -> returns -> trades
  metrics.py         cumulative return, Sharpe, max drawdown
  sweep.py           make the SMA and RSI models, run them on many cores, drop rare models
  score.py           window average, std and score for each model
  save.py            names each run, reads and writes files in reports/
  plotting/          style.py, candles.py, signals.py, equity.py
  stages/            data.py, backtest.py, plot.py (each has run(cfg))
tests/               one test file per module
data/                cached prices (not in Git)
reports/             figures/, results/, trades/, summary/
```

## 5. Key assumptions

| | |
|---|---|
| Data | BTCUSDT spot, Binance, 2018-01-01 to 2024-12-31, UTC, bars labelled by open time |
| Periods | Warm-up to 2018-07-31, train 2018-08 to 2022-12, test 2023-2024 |
| Direction | Long or flat (1 or 0), no shorting |
| Execution | `position = signal.shift(1)`: a signal at bar t's close is filled at bar t+1's open. Only the engine shifts |
| Costs | 15 bps per side (fee 10, half-spread 1, slippage 4), charged on each change in position |
| Sharpe | Daily returns at every timeframe, × √365, risk-free rate 0 |
| Missing bars | Filled with the last close (`ffill`), never `bfill` |

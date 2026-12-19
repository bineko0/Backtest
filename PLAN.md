# Phase 1 Plan: RSI and SMA Backtest

Covers the three required exercises, a parameter search for the best SMA and RSI models, and the end-of-week-2 deliverables. The math topics (OLS, MSE gradient) are separate.

Dates assume Day 1 is Wed 16 Dec 2026 and there are 10 working days, Monday to Saturday (Sundays off), ending Sat 26 Dec.

## 1. What "done" means

| Exercise | Finished when |
|---|---|
| 1. Two strategies | RSI and SMA Crossover each turn prices into a signal, and tests pass |
| 2. Backtest engine | One engine runs both strategies and returns trades, PnL, a summary and a plot |
| 3. Parameter search | Each strategy is tested over a grid of its three parameters (SMA: `data_frequency`, `fast`, `slow`; RSI: `period`, `buy_below`, `sell_above`), and one model of each is chosen by a rule written down in advance |
| 4. Performance analysis | Each notebook compares the strategy with Buy & Hold: cumulative return, Sharpe and max drawdown, gross and net |

Also due: a before/after lookahead example, a documented repo, and daily logs.

## 2. Default setup and parameters to test

Start with the defaults. Don't wait for answers.

| Decision | Default | Why |
|---|---|---|
| Asset and period | BTCUSDT spot, 2018-01-01 to 2024-12-31 | Binance only opened this pair in August 2017, so 2015 is not available. 2018 is the first full year |
| Data source | Binance public files through `binance-historical-data` | Free, no account, and has intraday bars |
| Timeframe | SMA parameter `data_frequency`. Default `1h` | See below |
| Bar times | UTC, labelled by **open** time | The 10:00 bar on `1h` closes at 11:00, so its close is not known at 10:00 |
| Direction | Long or flat (position 1 or 0) | "Sell" closes the position. No short selling |
| SMA | Parameters `fast` and `slow`, in bars. Default 20 and 50 | See below |
| RSI | Parameters `period`, `buy_below`, `sell_above`. Default 14, 30, 70, Wilder smoothing | Standard version. See below |
| Costs | 15 bps per side: fee 10, half-spread 1, slippage 4 | An assumption, so keep it adjustable. Use your exchange's real fee if you have one |
| Execution | Position = `signal.shift(1)`, filled at the open of bar t+1 | The signal is only known after the close of bar t, so the next open is the first price you can trade at |
| Sharpe | Daily returns at every timeframe, risk-free rate 0, × √365 | One rule makes timeframes comparable. Crypto trades every day |

### The parameters to test

Each strategy has three parameters, and a model is one choice of all three. Nothing in the code may assume a fixed value for any of them.

**SMA Crossover**

| Parameter | Meaning | Values to test |
|---|---|---|
| `data_frequency` | Length of one bar (the timeframe) | `15m`, `30m`, `1h`, `4h`, `1d` |
| `fast` | Bars in the fast average | 10, 20, 30, 50 |
| `slow` | Bars in the slow average | 40, 50, 100, 200 |

Only pairs with `fast < slow` are valid. That leaves 14 pairs, including 20/50 and 30/40, so 14 × 5 timeframes = **70 SMA models**.

**RSI**

| Parameter | Meaning | Values to test |
|---|---|---|
| `period` | Bars used to average gains and losses | 7, 14, 21 |
| `buy_below` | Buy when RSI falls below this | 20, 25, 30 |
| `sell_above` | Sell when RSI rises above this | 70, 75, 80 |

Every combination is valid, because `buy_below` is always below `sell_above`. That gives 3 × 3 × 3 = **27 RSI models**, all on `1h`. The timeframe is not an RSI parameter: `1h` gives enough trades (279 buys and sells on train with the defaults), while `1d` gives only 11.

In total that is **97 models**.

- `fast`, `slow` and `period` count **bars, not days**. SMA 20/50 covers 20 and 50 days on `1d`, but 20 and 50 hours on `1h`. These are different strategies.
- `1m` and `1s` are an optional extra (Day 8). `1s` has 86,400 bars a day, and one month is a 60-90 MB download.

### Choosing the best model without fooling yourself

The best of 70 SMA models, or of 27 RSI models, will look good partly by luck. To find out how much is luck, judge it on data that played no part in choosing it.

| Period | Dates | Use |
|---|---|---|
| Warm-up | 2018-01-01 to 2018-07-31 | Fills the averages (SMA200 on `1d` needs 200 days). Not scored |
| Train | 2018-08-01 to 2022-12-31 | Run all 97 models and choose one SMA model and one RSI model |
| Test | 2023-01-01 to 2024-12-31 | Run the two chosen models **once** and report the result, good or bad |

Selection rule, fixed before the search and applied to each strategy separately:

1. Drop models with fewer than 15 round trips on train.
2. Score each remaining model by the average **net** Sharpe of itself and its neighbours in the grid: models one step away in a single parameter. For SMA that is the next `fast` or `slow` value on the same `data_frequency`. For RSI it is the next `period`, `buy_below` or `sell_above` value. A good model should sit among other good models. A single high value surrounded by poor ones is probably luck.
3. The highest score wins.

Write down any change to the grid, dates or rule before running the search. If you change the model after seeing the test result, the test period is no longer a fair test.

## 3. Structure and workflow

```
main.py              the only file you run: python main.py data | backtest | plot | sweep | all
setting.yaml         every parameter (data, periods, strategy, costs, shift, plot, sweep grids)
src/
  config.py          load_config(): setting.yaml -> dict, with --set KEY=VALUE overrides
  data_loader.py     download from Binance at any timeframe, cache, check
  strategies.py      Strategy base class, SMACrossover(fast, slow), RSIStrategy, BuyAndHold
  costs.py           CostModel (fee, half-spread, slippage)
  engine.py          signal -> position -> PnL -> trades
  metrics.py         cumulative return, Sharpe, drawdown
  sweep.py           (Day 8) run every SMA (data_frequency, fast, slow) and RSI (period, buy_below, sell_above) model, one table per strategy
  plotting/
    style.py         dark theme and figure size, shared by every chart
    candles.py       candlestick chart
    signals.py       buy/sell markers (later: SMA lines, RSI panel)
    equity.py        (Day 7) equity gross/net/Buy & Hold, drawdown below
    heatmaps.py      (Day 8) sweep heatmaps
  stages/            one file per stage, each has run(cfg)
    data.py          load or download prices
    backtest.py      one strategy through the engine -> reports/results/, reports/trades/
    plot.py          candles + signals -> reports/figures/
    sweep.py         (Day 8) both sweeps -> reports/sweeps/
tests/               one test file per module
notebooks/           (Day 9) 01_sma.ipynb, 02_rsi.ipynb
reports/
  figures/           saved charts
  results/           bar-by-bar result per run
  trades/            trades list per run
  sweeps/            (Day 8) one table per strategy
logs/LOG.md          daily log
```

Two rules keep this easy to find and check:

- **Modules in `src/` only define functions and classes.** Importing them runs nothing. No `if __name__ == "__main__":` blocks.
- **Stages run things.** A stage reads its values from `cfg` (that is, `setting.yaml`), calls the modules and saves to `reports/`. Nothing is hard-coded in a stage. The YAML keys are spelled like the function arguments, so `SMACrossover(**cfg["sma"])` and `CostModel(**cfg["costs"])` need no translation.

```
data_frequency                    -> Loader   -> prices
fast, slow
  or period, buy_below, sell_above -> Strategy -> signal (decided at the close of bar t)
                                   -> Engine   -> position = signal.shift(1)
                                               -> gross return = gap return x previous bar's position,
                                                                 compounded with bar return x this bar's position
                                               -> net return = gross return - turnover x cost
                                   -> Metrics  -> summary, trades, plot
Sweep: repeat all of this for each of the 97 models
```

**Only the engine shifts.** Strategies return the unshifted signal. If both shift, trades are a bar late; if neither does, you have lookahead.

Repeat this loop for each step:

1. Write down the input, the output and one small example worked out by hand.
2. Turn that example into a test.
3. Write the code until the test passes.
4. Explain each line aloud without help. Rewrite or look up anything you can't explain, including AI-written code.
5. Commit on `local` and add a log entry.

## 4. Timeline

| Day | Date | Work | Checkpoint |
|---|---|---|---|
| 1 | Wed 16 Dec | Setup, decisions | |
| 2 | Thu 17 Dec | Binance data loader, SMA signal | |
| 3 | Fri 18 Dec | Data checks, all timeframes, strategy parameters | A: data |
| 4 | Sat 19 Dec | RSI signal | B: signals |
| 5 | Mon 21 Dec | Engine: position, PnL, costs | C: engine |
| 6 | Tue 22 Dec | Trades list, metrics | |
| 7 | Wed 23 Dec | Plots, default runs, lookahead demo | D: results |
| 8 | Thu 24 Dec | SMA and RSI parameter search on train, then one test run | E: best model |
| 9 | Fri 25 Dec | SMA and RSI notebooks, README | F: reports |
| 10 | Sat 26 Dec | Review, buffer, mentor walkthrough | G: hand-in |

If you fall behind, cut the `1m`/`1s` extra and optional charts first, then shrink the grid. Never cut the shift, the costs, the tests or the train/test split.

## 5. Step by step

### Day 1: Setup
- [x] Activate the environment: `.venv\Scripts\Activate.ps1`
- [x] Create `tests/`, `logs/LOG.md` and the empty modules in `src/`
- [x] Add `pytest.ini` with `[pytest]` and, on the next line, `pythonpath = src`
- [x] Send the section 2 decisions to your mentor
- [x] Send the updated section 2: Binance, the 70 models, the train/test dates and the selection rule

### Days 2-3: Data loader
Boxes are ticked only for what the Binance loader does now.

- [x] Download from Binance with the ticker, dates and timeframe as arguments
- [x] Both dates are included, so `2024-12-31` is the last day
- [x] Handle both timestamp formats: Binance spot files use milliseconds up to 2024 and microseconds from 2025
- [x] Cache one file per ticker, market, timeframe and period in `data/`, which Git ignores
- [x] Stop if the data does not reach the first and last day
- [x] Label times as UTC
- [x] **Report** missing bars, then fill them with the last known close (`ffill`): open, high, low and close all equal it, and volume is 0. Binance had outages, so gaps are expected
- [x] Report bars that don't start on a round time, then drop them and fill them like missing bars
- [x] Never use `bfill`, because it copies future prices into the past
- [x] Rewrite `tests/test_data_loader.py`, which is empty now. Use small made-up data, so tests need no internet
- [x] Download all five timeframes

**Checkpoint A**
- [x] Row counts for 2018-01-01 to 2024-12-31 match:

  | Timeframe | Bars expected | Bars received | Off round times |
  |---|---|---|---|
  | `15m` | 245,472 | 244,942 | 81 |
  | `30m` | 122,736 | 122,477 | 85 |
  | `1h` | 61,368 | 61,248 | 43 |
  | `4h` | 15,342 | 15,326 | 0 |
  | `1d` | 2,557 | 2,557 | 0 |

- [x] You can explain the gaps. The largest is the outage of 8-9 February 2018. The bars after it start at odd times such as 09:28:14. All of this is in the warm-up, so it is never scored
- [x] You can explain survivorship bias. Bitcoin is itself a survivor: we test it because it succeeded, while many other coins went to zero
- [x] You can explain corporate actions (stock splits, dividends) and why they don't affect Bitcoin. Crypto's equivalents are forks, token swaps and delistings

### Days 2-4: Strategies
- [x] Base class `Strategy` with `generate_signals(prices)`, returning 0 or 1 for each bar
- [x] `BuyAndHold`: always 1
- [x] `SMACrossover(fast=20, slow=50)`: 1 when the fast average is above the slow one, otherwise 0. The first `slow - 1` bars are 0
- [x] Raise `ValueError` unless `0 < fast < slow`, so a search can't run a meaningless pair
- [x] `RSIStrategy(period=14, buy_below=30, sell_above=70)`: average gains and losses with `ewm(alpha=1/period, adjust=False, min_periods=period)`
- [x] RSI must remember its state: 1 below `buy_below`, 0 above `sell_above`, and the previous value in between (`ffill`). Before the first signal it is 0
- [x] Strategies never mention the timeframe. They only see bars
- [x] Test for RSI
- [x] Intuitive for RSI (still something missing, because plotting point out some counter-intuitive results)

A common RSI mistake is holding only on bars when RSI < 30. The rule is to buy below 30 and **keep holding** until RSI goes above 70.

**Checkpoint B**
- [x] RSI stays between 0 and 100, and signals contain only 0 and 1
- [x] **No-lookahead test:** signals from the first 500 rows equal the first 500 signals from the full data (build in \tests)
- [x] On a price chart with buy and sell markers, the signals look right on both `1h` and `1d` (look at `src/stages/plot.py`)

### Day 4: Restructure (config, main, stages)
- [x] Move the existing code into the layout in section 3: `plotting/` package, `__main__` blocks into `stages/`, `reports/` subfolders
- [ ] `src/config.py`: `load_config()` and `apply_override()`, with tests in `tests/test_config.py`
- [ ] `main.py`: run stages by name or `all`, with `--set KEY=VALUE`
- [ ] Replace each `TODO(config)` in `stages/` with the value from `cfg`
- [ ] `save_to_csv` writes to `reports/results/` and `reports/trades/`
- [ ] Update the structure and "how to run" parts of the README

### Day 5: Engine core
- [x] `position = signal.shift(1)`, with the first value 0
- [x] Gross return with fills at the open:

  ```python
  prev_position = position.shift(1).fillna(0)
  gap_return = (open_ / close.shift(1) - 1).fillna(0)  # previous close -> this open
  bar_return = close / open_ - 1                       # this open -> this close
  gross = (1 + prev_position * gap_return) * (1 + position * bar_return) - 1
  ```

  Trades happen at the open, so the previous bar's position earns the move between bars and this bar's position earns the move within it. Crypto trades nonstop, so the move between bars is usually close to zero.
- [x] `turnover = abs(position change)`. Count the first entry as a trade
- [x] `net = gross - turnover * cost_rate`, where 15 bps = 0.0015
- [x] `equity = (1 + returns).cumprod()`
- [x] The engine works on bars and never mentions the timeframe
- [x] To score one period, compute the signal on the full data first, then cut prices and signal to that period. Every run starts flat

Make this your first engine test, using a cost of 10 bps per side:

| Bar | Open | Close | Signal | Position | Gross | Net |
|---|---|---|---|---|---|---|
| 1 | 100 | 100 | 0 | 0 | 0% | 0% |
| 2 | 100 | 105 | 1 | 0 | 0% | 0% |
| 3 | 100 | 110 | 1 | 1 | +10% | +9.9% |
| 4 | 110 | 99 | 0 | 1 | -10% | -10% |
| 5 | 108.9 | 100 | 0 | 0 | +10% | +9.9% |

Total: **+8.90% gross, +8.70% net**. You buy at the bar 3 open (100) and sell at the bar 5 open (108.9). Bar 5 has position 0 but still earns +10%, because you hold between bars and sell at the open. Without the shift, gross becomes **+10%**. That difference is lookahead bias.

**Checkpoint C (the most important one)**
- [x] The table above passes as a test
- [x] With zero cost, net equals gross
- [x] Changing a future price does not change any earlier result
- [x] You can explain why the shift exists and why it is in the engine

### Day 6: Trades and metrics
- [x] Trades list: entry date and price, exit date and price, gross and net return, time held. Entry and exit prices are **open** prices
- [x] Mark a trade still open on the last bar as open. Don't drop it
- [x] Cumulative return: `equity.iloc[-1] - 1`
- [x] Daily equity: `equity.resample("1D").last()`, whatever the timeframe. Daily returns come from this, with the first day measured from a starting equity of 1
- [x] Sharpe: `mean / std * sqrt(365)` of daily returns. Return NaN if the standard deviation is 0
- [x] Max drawdown: the lowest value of `daily equity / running peak - 1`, with the peak starting at 1
- [x] Test each metric on a small example worked out by hand

### Day 7: Plots, default runs, lookahead demo
- [ ] Plot equity (strategy gross, strategy net, Buy & Hold) with drawdown below it, in `src/plotting/equity.py`. Use a log scale for equity
- [ ] Run SMA 20/50, RSI and Buy & Hold through the same engine with the same dates and costs
- [ ] Compare shift 0 (wrong) with shift 1 (correct)
- [ ] Use the **train period only**. Don't look at test results yet

**Use SMA for the lookahead demo.** RSI buys just after a fall, so without the shift it also takes that bar's loss, and lookahead makes RSI look worse. It is still a bug, and it makes a good point for your RSI notebook.

**Checkpoint D:** compare with these reference values, from a separate quick calculation on the train period (2018-08-01 to 2022-12-31) using the section 2 defaults.

| Timeframe | Run | Cum. return gross | Cum. return net | Sharpe gross | Sharpe net | Max DD net | Buys + sells |
|---|---|---|---|---|---|---|---|
| `1h` | Buy & Hold | 116% | 115% | 0.61 | 0.61 | -76.6% | 1 |
| `1h` | SMA 20/50, shift 1 | 301% | **1.3%** | 0.89 | 0.25 | -70.4% | 917 |
| `1h` | SMA 20/50, shift 0 (wrong) | 1,375% | 273% | 1.51 | 0.85 | -52.9% | 917 |
| `1h` | RSI, shift 1 | -70% | -80% | -0.23 | -0.41 | -81.1% | 279 |
| `1h` | RSI, shift 0 (wrong) | -99.8% | -99.9% | -2.47 | -2.65 | -99.9% | 279 |
| `1d` | Buy & Hold | 118% | 117% | 0.61 | 0.61 | -76.6% | 1 |
| `1d` | SMA 20/50, shift 1 | 373% | 348% | 0.95 | 0.93 | -58.6% | 35 |
| `1d` | SMA 20/50, shift 0 (wrong) | 428% | 402% | 1.00 | 0.98 | -54.5% | 35 |
| `1d` | RSI, shift 1 | -28% | -29% | 0.07 | 0.06 | -50.4% | 11 |
| `1d` | RSI, shift 0 (wrong) | -79% | -80% | -0.44 | -0.45 | -80.4% | 11 |

For a large difference, check the shift, the RSI smoothing, the first-entry cost and the dates, in that order. Don't adjust the code just to match.

The main lesson is in the `1h` SMA row: 917 trades at 15 bps turn a 301% gain into almost nothing. Shorter timeframes trade more often, so always choose on net results.

### Day 8: Parameter search
- [ ] `run_sma_sweep(data_frequencies, fasts, slows, start, end, cost)` in `src/sweep.py`:

  ```python
  for data_frequency in data_frequencies:
      prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", data_frequency)
      for fast, slow in product(fasts, slows):     # from itertools
          if fast >= slow:
              continue
          signal = SMACrossover(fast, slow).generate_signals(prices)
          # cut to start:end, run the engine, add one row of metrics
  ```

- [ ] `run_rsi_sweep(periods, buy_belows, sell_aboves, start, end, cost)` in the same file, on `1h` prices:

  ```python
  prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", "1h")
  for period, buy_below, sell_above in product(periods, buy_belows, sell_aboves):
      signal = RSIStrategy(period, buy_below, sell_above).generate_signals(prices)
      # cut to start:end, run the engine, add one row of metrics
  ```

- [ ] One row per model: its three parameters, gross and net return, gross and net Sharpe, max drawdown, round trips, share of time invested
- [ ] Test: the SMA row for `1h` 20/50 and the RSI row for 14/30/70 each equal a single run of the engine
- [ ] `src/stages/sweep.py` reads the grids from `cfg["sweep"]`, runs both sweeps on **train** and saves the two tables to `reports/sweeps/`
- [ ] SMA heatmaps: one per `data_frequency`, `fast` against `slow`. RSI heatmaps: one per `period`, `buy_below` against `sell_above`, in `src/plotting/heatmaps.py`. Use the same colour scale for all heatmaps of one strategy
- [ ] Apply the selection rule from section 2 to each strategy and write both chosen models in the log
- [ ] Only then run the **test** period, once. For each strategy, run the chosen model and the default model (SMA 20/50 on the same `data_frequency`, RSI 14/30/70). Add Buy & Hold

Optional, after everything else works:
- [ ] `1m` on the same dates: about 3.7 million bars. The loader converts timestamps one row at a time, so make that step faster first
- [ ] `1s` on a single month. Report it separately and don't rank it with the others, because the dates differ

**Checkpoint E**
- [ ] The SMA table has 70 rows and the RSI table has 27, all scored on the same dates
- [ ] Both choices were logged before the test run
- [ ] You can explain the difference between the train and test Sharpe

### Day 9: Notebooks and README
Import from `src/` in the notebooks and don't copy engine code into them. Use the same outline in both:

1. The idea, the rule and the parameters
2. Data and assumptions, including costs
3. Signals on a price chart
4. Results table (gross, net, Buy & Hold) and equity/drawdown plot
5. Lookahead: shift 0 against shift 1
6. Parameter search: heatmaps, the chosen model, and train against test
7. Analysis: when it works, when it fails, what costs do, and limitations

Questions to answer in the analysis:
- [ ] Does the chosen model still beat Buy & Hold on the test period? If not, why not?
- [ ] How does the timeframe change the number of trades and the gap between gross and net?
- [ ] Are the good models next to each other in the heatmap, or scattered?
- [ ] Is the drawdown smaller than Buy & Hold, and is it worth any lost return?
- [ ] Are there enough trades to trust the result? On train, RSI on `1d` trades only 11 times
- [ ] What happens to net Sharpe at 30 and 50 bps?

README: purpose, structure, setup, how to run, assumptions, results table, limitations.

**Checkpoint F**
- [ ] Both notebooks run from top to bottom with *Restart Kernel and Run All*
- [ ] Every number in the text matches the output

### Day 10: Review and hand-in
**Checkpoint G**
- [ ] A fresh clone works using only the README
- [ ] `pytest` passes
- [ ] No data files or secrets are committed
- [ ] Logs are up to date
- [ ] `local` is merged into `main` on GitHub
- [ ] You can answer the questions below without notes

## 6. Questions your mentor may ask

1. Where could lookahead enter this project, and how do you prove it doesn't?
2. Why multiply by √365 here and not √252? Why use daily returns even for hourly bars?
3. Why is cost charged on the change in position, not on the position?
4. What does a Sharpe of 0.9 mean? What does it hide?
5. Why can RSI be below 30 while the price keeps falling?
6. Which strategy is momentum/trend following, and which is mean reversion?
7. Which of your assumptions is least realistic?
8. You tested 97 models. How do you know the best one isn't just lucky?
9. Why can't you choose the model on the test period?
10. Why is SMA 20/50 on `1h` a different strategy from SMA 20/50 on `1d`?

## 7. Daily log template

```
## YYYY-MM-DD (Day N)
Done:
Difficulties:
Questions:
Next:
```

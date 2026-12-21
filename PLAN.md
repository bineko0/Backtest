# Phase 1 Plan: RSI and SMA Backtest

The goal is a **final result** for each strategy: how well it works after costs, compared with Buy & Hold. There are two cases.

| Case | How the parameters are chosen | Final result | Status |
|---|---|---|---|
| **1. Fixed** | Once, from the train period | One run on the test period (2023-2024) | **Now** |
| **2. Weekly** | Again every week, from past data only | One joined run up to 31 Dec 2024 | Later, see section 6 |

Case 2 starts only after the Case 1 final result is in the log. It needs topics I haven't learned yet, and those are listed in section 6 too.

The plan also covers the three required exercises and the end-of-week-2 deliverables. The math topics (OLS, MSE gradient) are separate.

Dates assume Day 1 is Wed 16 Dec 2026 and there are 10 working days, Monday to Saturday (Sundays off), ending Sat 26 Dec.

## 1. What "done" means

| Exercise | Finished when |
|---|---|
| 1. Two strategies | RSI and SMA Crossover each turn prices into a signal, and tests pass |
| 2. Backtest engine | One engine runs both strategies and returns trades, PnL, a summary and a plot |
| 3. Parameter search | Every model in the SMA and RSI matrices is run on train, and one model of each is chosen from a stable cluster by a rule written down in advance |
| 4. Final result, Case 1 | The chosen models are run once on test and the table below is filled in |
| 5. Performance analysis | Each notebook explains the final result: cumulative return, Sharpe and max drawdown, gross and net, against Buy & Hold |

Also due: a before/after lookahead example, a documented repo, and daily logs.

### The final result table (Case 1)

| Model | Net Sharpe, train | Net Sharpe, test | Cum. return, gross | Cum. return, net | Max DD, net | Round trips | Time invested |
|---|---|---|---|---|---|---|---|
| SMA, chosen | | | | | | | |
| SMA 20/50 | | | | | | | |
| SMA 34/89 | | | | | | | |
| SMA 50/200 | | | | | | | |
| RSI, chosen | | | | | | | |
| RSI 14/30/70 | | | | | | | |
| Buy & Hold | | | | | | | |

Every column after the first Sharpe is measured on test. The main number is **net Sharpe on test, compared with Buy & Hold**. The other columns explain it.

The three classic SMA pairs come from my mentor: some traders don't look for the best parameters, they use pairs that have held up in many market conditions. They are not chosen from our data, so they show whether the search was worth doing.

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

Each strategy has three parameters, and a model is one choice of all three. The models of a strategy form a matrix (m × n × p). Nothing in the code may assume a fixed value for any parameter.

**SMA Crossover** (my mentor's matrix, about 100 × 200, one per timeframe)

| Parameter | Meaning | Values to test |
|---|---|---|
| `fast` | Bars in the fast average | 2, 3, 4, ... 100 |
| `slow` | Bars in the slow average | 3, 4, 5, ... 200 |
| `data_frequency` | Length of one bar (the timeframe) | `15m`, `30m`, `1h`, `4h`, `1d` |

Only pairs with `fast < slow` are valid. That leaves 14,751 pairs, so 14,751 × 5 timeframes = **73,755 SMA models**.

**RSI** (on `1h` only)

| Parameter | Meaning | Values to test |
|---|---|---|
| `period` | Bars used to average gains and losses | 6, 8, 10, ... 30 |
| `buy_below` | Buy when RSI falls below this | 20, 22, 24, ... 40 |
| `sell_above` | Sell when RSI rises above this | 60, 62, 64, ... 80 |

Every combination is valid, because `buy_below` is always below `sell_above`. That gives 13 × 11 × 11 = **1,573 RSI models**. They all use `1h`, which gives enough trades (279 buys and sells on train with the defaults), while `1d` gives only 11.

In total that is **75,328 models**. The old grids (14 SMA pairs, 27 RSI models) had too few points to show a cluster.

- `fast`, `slow` and `period` count **bars, not days**. SMA 20/50 covers 20 and 50 days on `1d`, but 20 and 50 hours on `1h`. These are different strategies.
- The search is fast enough as it is. Measured on this PC with the current engine, one full SMA matrix takes about 14 minutes on `15m`, 7 on `30m`, 3 on `1h` and 2 each on `4h` and `1d`: about 30 minutes in total.

### Choosing the best model without fooling yourself

The best of 73,755 models will look good partly by luck. Two things protect us: choose a **stable cluster** and not the single best cell, then judge the choice on data that played no part in choosing it.

| Period | Dates | Use |
|---|---|---|
| Warm-up | 2018-01-01 to 2018-07-31 | Fills the averages (SMA200 on `1d` needs 200 days). Not scored |
| Train = in-sample (IS) | 2018-08-01 to 2022-12-31 | Run all models and choose one SMA model and one RSI model |
| Test = out-of-sample (OOS) | 2023-01-01 to 2024-12-31 | Run the chosen models **once** and report the result, good or bad |

A **stable cluster** is an area of the matrix where all the models are good and similar to each other. If 20/50 is good, then 18/47 and 23/55 should be good too. One high value surrounded by poor ones is probably luck.

Selection rule, fixed before the search and applied to each strategy separately:

1. **Drop** models with fewer than 15 round trips on train.
2. **Draw a window** around each model.
   - SMA: `fast` ± 5 and `slow` ± 10 on the same `data_frequency`, so 11 × 21 = 231 models.
   - RSI: one step each way in all three parameters, so 3 × 3 × 3 = 27 models.
3. **Skip** a model if its window is not full: it goes past the edge of the matrix, crosses the `fast < slow` line, or contains a dropped model.
4. **Score** = average net Sharpe in the window − standard deviation of net Sharpe in the window. A high average means the cluster is good. A small standard deviation means it is stable.
5. **Choose** the model with the highest score. For SMA, compare all five timeframes together.

Example with three models per window:

| Window | Net Sharpes | Average | Std | Score |
|---|---|---|---|---|
| A | 0.8, 0.9, 1.0 | 0.90 | 0.08 | **0.82** |
| B | 0.2, 2.0, 0.2 | 0.80 | 0.85 | -0.05 |

B contains the best single model (2.0), but A wins because it is stable.

How many models can be chosen after steps 1-3: 11,036 on each of `15m`, `30m`, `1h` and `4h`, only 493 on `1d`, and 779 for RSI. Most `1d` models trade too rarely. This was checked by counting trades only, without looking at any return.

The window size and the "average − std" score are our own choices, not my mentor's (see the questions in section 6). Write down any change to the matrix, dates or rule **before** running the search. If you change the model after seeing the test result, the test period is no longer a fair test.

## 3. Structure and workflow

```
main.py              the only file you run: python main.py data | backtest | plot | all | sweep | final
setting.yaml         every parameter (data, periods, strategy, costs, shift, plot, sweep grids)
src/
  config.py          load_config(): setting.yaml -> dict, with --set KEY=VALUE overrides
  data_loader.py     download from Binance at any timeframe, cache, check
  strategies.py      Strategy base class, SMACrossover(fast, slow), RSIStrategy, BuyAndHold
  costs.py           CostModel (fee, half-spread, slippage)
  engine.py          signal -> position -> PnL -> trades
  metrics.py         cumulative return, Sharpe, drawdown, one summary row per run
  save.py            file names, read and write everything in reports/
  sweep.py           (Days 5-7) run every SMA and RSI model, then score the clusters
  plotting/
    style.py         dark theme and figure size, shared by every chart
    candles.py       candlestick chart
    signals.py       buy/sell markers, SMA lines, RSI panel
    equity.py        equity gross/net/Buy & Hold, drawdown below
    heatmaps.py      (Day 6) sweep heatmaps
  stages/            one file per stage, each has run(cfg)
    data.py          load or download prices
    backtest.py      one strategy through the engine -> reports/results/, reports/trades/
    plot.py          candles + signals -> reports/figures/
    sweep.py         (Day 5) both searches, train only -> reports/sweeps/
    final.py         (Day 7) chosen and classic models, test only -> reports/summary/
tests/               one test file per module
notebooks/           (Day 8) 01_sma.ipynb, 02_rsi.ipynb
reports/
  figures/           saved charts
  results/           bar-by-bar result per run
  trades/            trades list per run
  summary/           metrics per run, and the final result table
  sweeps/            (Day 6) one table per matrix
  report.tex         written report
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
Search: repeat all of this for each model on train -> cluster scores -> one chosen model per strategy
Final:  run the chosen models once on test         -> FINAL RESULT
```

**Only the engine shifts.** Strategies return the unshifted signal. If both shift, trades are a bar late; if neither does, you have lookahead.

Repeat this loop for each step:

1. Write down the input, the output and one small example worked out by hand.
2. Turn that example into a test.
3. Write the code until the test passes.
4. Explain each line aloud without help. Rewrite or look up anything you can't explain, including AI-written code.
5. Commit on `local` and add a log entry.

## 4. Timeline

Days 1-4 went faster than planned, so the parameter search gets three days.

| Day | Date | Work | Checkpoint |
|---|---|---|---|
| 1 | Wed 16 Dec | Setup, decisions (done) | |
| 2 | Thu 17 Dec | Binance data loader, SMA signal (done) | A: data |
| 3 | Fri 18 Dec | RSI signal, engine, trades, metrics (done) | B: signals, C: engine |
| 4 | Sat 19 Dec | Restructure, plots, default runs, lookahead demo (done) | D: results |
| 5 | Mon 21 Dec | Search code and its tests, small trial run | |
| 6 | Tue 22 Dec | Full search on train, heatmaps | |
| 7 | Wed 23 Dec | Cluster scores, choose and log, then one test run | **E: final result, Case 1** |
| 8 | Thu 24 Dec | SMA and RSI notebooks | |
| 9 | Fri 25 Dec | README, report, start the topics in section 6 | F: reports |
| 10 | Sat 26 Dec | Review, buffer, mentor walkthrough | G: hand-in |

Building Case 2 does not fit before 26 Dec unless Case 1 finishes early.

If you fall behind, cut the section 6 reading and optional charts first, then the `15m` and `30m` matrices. Decide that before you run the search, not after seeing results. Never cut the shift, the costs, the tests or the train/test split.

## 5. Step by step

### Day 1: Setup
- [x] Activate the environment: `.venv\Scripts\Activate.ps1`
- [x] Create `tests/`, `logs/LOG.md` and the empty modules in `src/`
- [x] Add `pytest.ini` with `[pytest]` and, on the next line, `pythonpath = src`
- [x] Send the section 2 decisions to your mentor
- [x] Send the updated section 2: Binance, the first small grid (70 SMA models), the train/test dates and the selection rule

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

### Days 2-3: Strategies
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
- [x] `src/config.py`: `load_config()` and `apply_override()`, with tests in `tests/test_config.py`
- [x] `main.py`: run stages by name or `all`, with `--set KEY=VALUE`
- [x] Replace each `TODO(config)` in `stages/` with the value from `cfg`
- [x] `save_to_csv` writes to `reports/results/` and `reports/trades/`
- [x] Update the structure and "how to run" parts of the README

### Day 3: Engine core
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

### Day 3: Trades and metrics
- [x] Trades list: entry date and price, exit date and price, gross and net return, time held. Entry and exit prices are **open** prices
- [x] Mark a trade still open on the last bar as open. Don't drop it
- [x] Cumulative return: `equity.iloc[-1] - 1`
- [x] Daily equity: `equity.resample("1D").last()`, whatever the timeframe. Daily returns come from this, with the first day measured from a starting equity of 1
- [x] Sharpe: `mean / std * sqrt(365)` of daily returns. Return NaN if the standard deviation is 0
- [x] Max drawdown: the lowest value of `daily equity / running peak - 1`, with the peak starting at 1
- [x] Test each metric on a small example worked out by hand

### Day 4: Plots, default runs, lookahead demo
- [x] Plot equity (strategy gross, strategy net, Buy & Hold) with drawdown below it, in `src/plotting/equity.py`. Use a log scale for equity
- [x] Run SMA 20/50, RSI and Buy & Hold through the same engine with the same dates and costs
- [x] Compare shift 0 (wrong) with shift 1 (correct)
- [x] Use the **train period only**. Don't look at test results yet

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

### Day 5: Search code
- [ ] Send my mentor the new matrix and selection rule (section 2) and the questions in section 6
- [ ] Replace the `sweep` block in `setting.yaml`. Each range is first value, last value, step, and the last value is included:

  ```yaml
  sweep:
    min_round_trips: 15
    sma:
      data_frequency: [15m, 30m, 1h, 4h, 1d]
      fast: [2, 100, 1]
      slow: [3, 200, 1]
      window: [5, 10]          # steps each way: fast, slow
    rsi:
      data_frequency: 1h
      period: [6, 30, 2]
      buy_below: [20, 40, 2]
      sell_above: [60, 80, 2]
      window: [1, 1, 1]        # steps each way: period, buy_below, sell_above
  ```

- [ ] Add `round_trips` and `time_invested` to `summarize()` in `src/metrics.py`, with tests. Count entries for `round_trips` (a trade still open at the end counts). `time_invested` is the average position
- [ ] `run_sma_sweep(prices, fasts, slows, start, end, cost_rate)` in `src/sweep.py`, for one timeframe:

  ```python
  for fast, slow in product(fasts, slows):         # from itertools
      if fast >= slow:
          continue
      signal = SMACrossover(fast, slow).generate_signals(prices)     # full history first
      result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
      rows.append({"fast": fast, "slow": slow, **summarize(result)})
  ```

- [ ] `run_rsi_sweep(prices, periods, buy_belows, sell_aboves, start, end, cost_rate)` in the same file: the same loop with three parameters
- [ ] Don't call `extract_trades` in the search. It is slow and the table doesn't need it
- [ ] Test: the `1h` 20/50 row and the RSI 14/30/70 row each equal a single run of the engine
- [ ] Test: `fast` 2-100 and `slow` 3-200 give 14,751 valid pairs
- [ ] `src/stages/sweep.py` always uses `cfg["periods"]["train"]`, never `run_period`, so it can't touch the test period
- [ ] Add `sweep` to `main.py`, but keep it out of `all`, because it takes about 30 minutes
- [ ] Trial run on a small matrix (`fast` 19-21, `slow` 49-51, `1h`) before the full one

### Day 6: Full search on train
- [ ] Run the full search. Save one file per matrix as soon as it finishes (`reports/sweeps/sma_1h.csv`, ...), so a crash doesn't lose everything
- [ ] SMA heatmaps in `src/plotting/heatmaps.py`: one per `data_frequency`, `fast` against `slow`, coloured by net Sharpe
- [ ] RSI heatmaps: one small panel per `period`, `buy_below` against `sell_above`
- [ ] Use the same colour scale for all heatmaps of one strategy, centred on 0
- [ ] Describe in the log what you see. Is there a cluster, or are the good models scattered? Is it in the same place on every timeframe?

### Day 7: Choose, then the final result
**Step 1: choose, on train only**
- [ ] `cluster_scores(matrix, window)` in `src/sweep.py`. `matrix` holds net Sharpe, with NaN for models that are invalid or dropped:

  ```python
  shape = [2 * steps + 1 for steps in window]              # (5, 10) -> 11 x 21
  axes = tuple(range(-len(shape), 0))                      # the window's own axes
  windows = np.lib.stride_tricks.sliding_window_view(matrix, shape)
  scores = windows.mean(axis=axes) - windows.std(axis=axes)
  ```

  One NaN makes the whole window NaN, which is exactly rule 3. The same code works for RSI's three parameters. `scores[0, 0]` belongs to the model in the **middle** of the first window, `matrix[5, 10]`, not to `matrix[0, 0]`.
- [ ] Test it on a small matrix worked out by hand, including one window with a NaN
- [ ] Apply the rule and mark the chosen model and its window on the heatmap
- [ ] Write both chosen models in the log with their score, window average and window std, then **commit**. The commit time proves the choice came before the test run

**Step 2: final result, on test, once**
- [ ] Put the chosen models in a new `final` block in `setting.yaml`, next to the classic pairs 20/50, 34/89, 50/200 and RSI 14/30/70. The classic SMA pairs use the same `data_frequency` as the chosen SMA model
- [ ] `src/stages/final.py`: run every model of the final result table on the test period and save `reports/summary/final_case1.csv`. Keep it out of `all`
- [ ] Equity and drawdown chart on test for each chosen model against Buy & Hold
- [ ] Copy the table into the log. Git ignores `.csv` files, so the log and the README are where it is kept

**Checkpoint E: final result, Case 1**
- [ ] Each full SMA table has 14,751 rows and the RSI table has 1,573, all scored on the same dates
- [ ] Both choices were committed before the test run
- [ ] The final result table is complete and nothing was changed after seeing it
- [ ] You can explain the difference between the train and test Sharpe
- [ ] You can explain why the chosen model is not simply the one with the highest Sharpe

### Days 8-9: Notebooks, README and report
Import from `src/` in the notebooks and don't copy engine code into them. Use the same outline in both:

1. The idea, the rule and the parameters
2. Data and assumptions, including costs
3. Signals on a price chart
4. Results table (gross, net, Buy & Hold) and equity/drawdown plot
5. Lookahead: shift 0 against shift 1
6. Parameter search: heatmaps, the stable cluster and the chosen model
7. **Final result:** the table from section 1, and train against test
8. Analysis: when it works, when it fails, what costs do, and limitations

Questions to answer in the analysis:
- [ ] Does the chosen model still beat Buy & Hold on the test period? If not, why not?
- [ ] How does the timeframe change the number of trades and the gap between gross and net?
- [ ] Are the good models next to each other in the heatmap, or scattered?
- [ ] Did the chosen SMA model beat 20/50, 34/89 and 50/200 on test? If not, what does that say about the search?
- [ ] 2023-2024 was mostly a rising market. How does that affect a strategy that is sometimes out of the market?
- [ ] Is the drawdown smaller than Buy & Hold, and is it worth any lost return?
- [ ] Are there enough trades to trust the result? On train, RSI on `1d` trades only 11 times
- [ ] What happens to net Sharpe at 30 and 50 bps?

README: purpose, structure, setup, how to run, assumptions, final result table, limitations.

Report (`reports/report.tex`): update Case 1 to the new matrices and selection rule, and add the final result table. Describe Case 2 as planned work.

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

## 6. Later: Case 2 and topics to learn

Don't start building this until the Case 1 final result is in the log.

### Case 2: parameters updated weekly

My mentor's point: when the data changes, the good cluster moves, so the parameters should move with it.

Every week:

1. Take only data from **before** Monday 00:00 UTC.
2. Score the whole matrix on that data and find the stable cluster with the same rule as Case 1.
3. Trade the chosen model from Monday to Sunday.
4. Move forward one week. Repeat until 31 Dec 2024.

Then join the weekly signals into one long signal and run the engine **once** on it. The engine doesn't change, and switching models costs money only when the position really changes. The final result is this whole run against Buy & Hold on the same dates.

There is no fixed train and test period here, but one rule stays: **a week is never traded with parameters chosen from that same week.** That would be lookahead. Done correctly, every traded week is out-of-sample. This method is called walk-forward.

To decide before running it:

| Decision | Suggestion | Why |
|---|---|---|
| How much past data to choose from | The last 52 weeks, chosen again every week | One week is too short: SMA 20/50 on `1h` makes only about 4 buys and sells a week, so its weekly Sharpe is mostly noise |
| First traded week | Monday 5 Aug 2019 | The first Monday with 52 weeks of scored data before it (from 2018-08-01) |
| Comparing with Case 1 | Also report Case 2 on 2023-2024 alone | The two cases can only be compared on the same dates |

By then the 2023-2024 result of Case 1 is already known, so fix these decisions before the first Case 2 run and don't adjust them afterwards.

### Topics to learn

From my mentor's messages. They said IS/OOS and Monte Carlo are needed to reduce part of the overfitting bias.

| Topic | In short | Where it will be used |
|---|---|---|
| Overfitting bias | The best of many models looks better than it really is | The reason for everything below |
| In-sample / out-of-sample (IS/OOS) | Choose on one part of the data, judge on another. Case 1 already does the simplest version (train and test). Still to learn: walk-forward, which repeats the split many times | Case 2 |
| Monte Carlo simulation | Shuffle or resample the returns or trades thousands of times to see what luck alone can produce | Check whether a final result is better than luck, in both cases |
| Market regimes | Periods when the market behaves differently: rising, falling, sideways | Split the results by regime. 20/50, 34/89 and 50/200 can be poor in one regime but stable overall |

### Questions for my mentor

1. Is "average − standard deviation of net Sharpe in a window" a good way to find a stable cluster, or do you use another way?
2. In Case 2, how much past data should each weekly choice use?
3. Is Case 2 expected by 26 Dec, or can it come after Phase 1?

## 7. Questions your mentor may ask

1. Where could lookahead enter this project, and how do you prove it doesn't?
2. Why multiply by √365 here and not √252? Why use daily returns even for hourly bars?
3. Why is cost charged on the change in position, not on the position?
4. What does a Sharpe of 0.9 mean? What does it hide?
5. Why can RSI be below 30 while the price keeps falling?
6. Which strategy is momentum/trend following, and which is mean reversion?
7. Which of your assumptions is least realistic?
8. You tested 75,328 models. How do you know the best one isn't just lucky?
9. What is a stable cluster, and why not choose the model with the highest Sharpe?
10. Why can't you choose the model on the test period?
11. Why is SMA 20/50 on `1h` a different strategy from SMA 20/50 on `1d`?
12. Why might SMA 20/50 beat your chosen model on the test period?

## 8. Daily log template

```
## YYYY-MM-DD (Day N)
Done:
Difficulties:
Questions:
Next:
```

# Phase 1 Plan: RSI and SMA Backtest

The goal is a **final result** for each strategy: how well it works after costs, compared with Buy & Hold. There are two cases.

| Case | How the parameters are chosen | Final result | Status |
|---|---|---|---|
| **1. Fixed** | Once, from the train period | One run on the test period (2023-2024) | **Now** |
| **2. Rolling** | Again every chunk of 10,000 candles: IS chooses, OOS filters | Live chunks joined, up to 31 Dec 2024 | Later, see section 6 |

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
| SMA, chosen (14/190, `4h`) | 1.21 | 1.70 | 246% | 224% | -30.8% | 21 | 62% |
| SMA 20/50 (`4h`) | 0.47 | 1.38 | 173% | 138% | -25.2% | 46 | 56% |
| RSI, chosen (21/38/83, `15m`) | 0.53 | 1.81 | 370% | 341% | -24.8% | 22 | 97% |
| RSI 14/30/70 (`15m`) | -0.60 | -0.19 | 62% | -18% | -37.5% | 226 | 47% |
| Buy & Hold (`4h`) | 0.61 | **2.02** | 466% | 465% | -26.2% | 1 | 100% |

Every column after the first Sharpe is measured on test. The main number is **net Sharpe on test, compared with Buy & Hold**. The other columns explain it. Run once on 22 Dec 2026 with `python main.py final`.

- Both chosen models lose to Buy & Hold on test (net Sharpe 1.70 and 1.81 against 2.02), but both beat their classic parameters (1.38 and -0.19).
- 2023-2024 was a strong rising market (Buy & Hold +465%). A long-or-flat strategy only gains on Buy & Hold by being out during falls, so time out of the market mostly cost return here.

The classic pairs are the standard defaults: SMA 20/50 and RSI 14/30/70. My mentor suggested SMA 20/50, 34/89 and 50/200, pairs some traders use because they have held up in many market conditions. I kept only 20/50, the default used everywhere else in this project, decided before the test run. The classic pairs are not chosen from our data, so they show whether the search was worth doing.

## 2. Default setup and parameters to test

Start with the defaults. Don't wait for answers.

| Decision | Default | Why |
|---|---|---|
| Asset and period | BTCUSDT spot, 2018-01-01 to 2024-12-31 | Binance only opened this pair in August 2017, so 2015 is not available. 2018 is the first full year |
| Data source | Binance public files through `binance-historical-data` | Free, no account, and has intraday bars |
| Timeframe | Parameter `data_frequency` of both strategies. Default `1h` | See below |
| Bar times | UTC, labelled by **open** time | The 10:00 bar on `1h` closes at 11:00, so its close is not known at 10:00 |
| Direction | Long or flat (position 1 or 0) | "Sell" closes the position. No short selling |
| SMA | Parameters `fast` and `slow`, in bars. Default 20 and 50 | See below |
| RSI | Parameters `period`, `buy_below`, `sell_above`. Default 14, 30, 70, Wilder smoothing | Standard version. See below |
| Costs | 15 bps per side: fee 10, half-spread 1, slippage 4 | An assumption, so keep it adjustable. Use your exchange's real fee if you have one |
| Execution | Position = `signal.shift(1)`, filled at the open of bar t+1 | The signal is only known after the close of bar t, so the next open is the first price you can trade at |
| Sharpe | Daily returns at every timeframe, risk-free rate 0, × √365 | One rule makes timeframes comparable. Crypto trades every day |

### The parameters to test

A model is one choice of a strategy's own parameters plus a timeframe (`data_frequency`). Both strategies are tested on the same five timeframes: `15m`, `30m`, `1h`, `4h` and `1d`. On each timeframe, the models of a strategy form one matrix: m × n for SMA, m × n × p for RSI. Nothing in the code may assume a fixed value for any parameter.

**SMA Crossover** (my mentor's matrix, about 100 × 200)

| Parameter | Meaning | Values to test |
|---|---|---|
| `fast` | Bars in the fast average | 2, 3, 4, ... 100 |
| `slow` | Bars in the slow average | 3, 4, 5, ... 200 |

Only pairs with `fast < slow` are valid. That leaves 14,751 pairs, so 14,751 × 5 timeframes = **73,755 SMA models**.

**RSI**

| Parameter | Meaning | Values to test |
|---|---|---|
| `period` | Bars used to average gains and losses | 2, 3, 4, ... 30 |
| `buy_below` | Buy when RSI falls below this | 10, 11, 12, ... 40 |
| `sell_above` | Sell when RSI rises above this | 60, 61, 62, ... 90 |

Every combination is valid, because `buy_below` is always below `sell_above`. That leaves 29 × 31 × 31 = 27,869 combinations, so 27,869 × 5 timeframes = **139,345 RSI models**.

In total that is **213,100 models**. The old grids (14 SMA pairs, 27 RSI models) had too few points to show a cluster.

- `fast`, `slow` and `period` count **bars, not days**. SMA 20/50 covers 20 and 50 days on `1d`, but 20 and 50 hours on `1h`. These are different strategies.
- The search takes about 1 hour 40 minutes in total: 30 minutes for SMA and 70 for RSI. This is an estimate from timing a sample of models on this PC, and it can vary with what else is running. The `15m` matrices are the slowest: about 14 minutes for SMA and 31 for RSI.

  | Timeframe | SMA (14,751 models) | RSI (27,869 models) |
  |---|---|---|
  | `15m` | 19 minutes | 44 minutes |
  | `30m` | 10 minutes | 18 minutes |
  | `1h` | 5 minutes | 12 minutes |
  | `4h` | 4 minutes | 7 minutes |
  | `1d` | 3 minutes | 5 minutes |

### Choosing the best model without fooling yourself

The best of 213,100 models will look good partly by luck. Two things protect us: choose a **stable cluster** and not the single best cell, then judge the choice on data that played no part in choosing it.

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
   - RSI: `period` ± 2, `buy_below` ± 2 and `sell_above` ± 2 on the same `data_frequency`, so 5 × 5 × 5 = 125 models.
3. **Skip** a model if its window is not full: it goes past the edge of the matrix, crosses the `fast < slow` line, or contains a dropped model.
4. **Score** = average net Sharpe in the window − standard deviation of net Sharpe in the window. A high average means the cluster is good. A small standard deviation means it is stable.
5. **Choose** the model with the highest score. Compare all five timeframes together.

Example with three models per window:

| Window | Net Sharpes | Average | Std | Score |
|---|---|---|---|---|
| A | 0.8, 0.9, 1.0 | 0.90 | 0.08 | **0.82** |
| B | 0.2, 2.0, 0.2 | 0.80 | 0.85 | -0.05 |

B contains the best single model (2.0), but A wins because it is stable.

How many models can be chosen after steps 1-3:

| Strategy | `15m` | `30m` | `1h` | `4h` | `1d` |
|---|---|---|---|---|---|
| SMA | 11,036 | 11,036 | 11,036 | 11,036 | 493 |
| RSI | 14,715 | 12,803 | 11,025 | 6,330 | 462 |

Most `1d` models trade too rarely, and so do RSI models with extreme levels such as 10/90. RSI 14/30/70 makes 140 round trips on `1h` but only 6 on `1d`, so rule 1 drops it there. This was checked by counting trades only, without looking at any return.

The window size and the "average − std" score are our own choices, not my mentor's (see the questions in section 6). Write down any change to the matrix, dates or rule **before** running the search. If you change the model after seeing the test result, the test period is no longer a fair test.

## 3. Structure and workflow

```
main.py              the only file you run: python main.py data | backtest | plot | all | sweep | heatmap | choose | final
setting.yaml         every parameter (data, periods, strategy, costs, shift, plot, sweep grids)
src/
  config.py          load_config(): setting.yaml -> dict, with --set KEY=VALUE overrides
  data_loader.py     download from Binance at any timeframe, cache, check
  strategies.py      Strategy base class, SMACrossover(fast, slow), RSIStrategy, BuyAndHold
  costs.py           CostModel (fee, half-spread, slippage)
  engine.py          signal -> position -> PnL -> trades
  metrics.py         cumulative return, Sharpe, drawdown, one summary row per run
  save.py            file names, read and write everything in reports/
  sweep.py           (Step 9) run every SMA and RSI model, drop rare models, sweep table -> matrix
  score.py           (Step 11) window average, std and score for each model, choose the best one
  plotting/
    style.py         dark theme and figure size, shared by every chart
    candles.py       candlestick chart
    signals.py       buy/sell markers, SMA lines, RSI panel
    equity.py        equity gross/net/Buy & Hold, drawdown below
    heatmaps.py      (Step 10) sweep heatmaps, one colour scale per strategy
    marks.py         (Step 11) star on the chosen model, box around its window
  stages/            one file per stage, each has run(cfg)
    data.py          load or download prices
    backtest.py      one strategy through the engine -> reports/results/, reports/trades/
    plot.py          candles + signals -> reports/figures/
    sweep.py         (Step 9) both searches, train only -> reports/sweeps/
    heatmap.py       (Step 10) one heatmap per sweep table -> reports/figures/
    choose.py        (Step 11) score, choose and mark one SMA and one RSI model -> reports/sweeps/, reports/figures/
    final.py         (Step 12) chosen and classic models: net Sharpe on train, everything else on test -> reports/summary/, reports/figures/
tests/               one test file per module
notebooks/           (Step 13) 01_sma.ipynb, 02_rsi.ipynb
reports/
  figures/           saved charts
  results/           bar-by-bar result per run
  trades/            trades list per run
  summary/           metrics per run, and the final result table
  sweeps/            (Step 10) one table per matrix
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

The steps are in section 5.

| Day | Date | Steps |
|---|---|---|
| 1-4 | Wed 16 - Sat 19 Dec | 1-8: data, strategies, engine, metrics, charts, default runs |
| 5 | Mon 21 Dec | Open items from steps 1-8, then 9: search code |
| 6 | Tue 22 Dec | 10: run the search on train |
| 7 | Wed 23 Dec | 11: choose the models, 12: **final result, Case 1** |
| 8 | Thu 24 Dec | 13: notebooks |
| 9 | Fri 25 Dec | 14: README and report, then start the topics in section 6 |
| 10 | Sat 26 Dec | 15: review and hand-in |

Building Case 2 does not fit before 26 Dec unless Case 1 finishes early.

If you fall behind, cut the section 6 reading and optional charts first, then the `15m` and `30m` matrices. Decide that before you run the search, not after seeing results. Never cut the shift, the costs, the tests or the train/test split.

## 5. Step by step

One sequence from start to finish. A box is ticked only when the code, a test or a saved file proves it. Last recheck: 22 Dec 2026.

### Step 1: Setup
- [x] Virtual environment, `requirements.txt`, and `pytest.ini` with `pythonpath = src`
- [x] Git ignores data files, `.csv` files and `.env`

### Step 2: Data loader (`data_loader.py`)
- [x] Download from Binance with ticker, dates and timeframe as arguments. Both end dates are included
- [x] Read both timestamp formats: milliseconds up to 2024, microseconds from 2025
- [x] Cache one file per ticker, market, timeframe and period in `data/`
- [x] Stop if the data does not reach the first and last day
- [x] Label times as UTC, and drop bars that don't start on a round time
- [x] Fill missing bars with the last close and volume 0. Never use `bfill`, because it copies future prices into the past
- [x] Tests use small made-up data, so they need no internet
- [x] All five timeframes are downloaded and the counts match:

  | Timeframe | Bars expected | Bars received | Off round times |
  |---|---|---|---|
  | `15m` | 245,472 | 244,942 | 81 |
  | `30m` | 122,736 | 122,477 | 85 |
  | `1h` | 61,368 | 61,248 | 43 |
  | `4h` | 15,342 | 15,326 | 0 |
  | `1d` | 2,557 | 2,557 | 0 |

The largest gap is the Binance outage of 8-9 February 2018. It is in the warm-up, so it is never scored.

### Step 3: Strategies (`strategies.py`)
- [x] `Strategy` base class: `generate_signals(prices)` returns 0 or 1 per bar and never mentions the timeframe
- [x] `BuyAndHold`: always 1
- [x] `SMACrossover`: 1 while the fast average is above the slow one. The first `slow - 1` bars are 0
- [x] `RSIStrategy`: Wilder smoothing with `ewm(alpha=1/period, adjust=False, min_periods=period)`. Buy below `buy_below`, then **keep holding** until RSI goes above `sell_above`
- [x] Both raise `ValueError` for impossible parameters
- [x] Tests: hand examples, RSI stays between 0 and 100, bad RSI levels are rejected
- [x] Test: `SMACrossover` rejects `fast >= slow`
- [x] No-lookahead tests: signals from the first rows equal the first signals from the full data
- [x] Those two tests use made-up prices, so `pytest` on a fresh clone needs no download

### Step 4: Costs and engine (`costs.py`, `engine.py`)
- [x] `CostModel` adds fee, half-spread and slippage into one rate per side
- [x] `position = signal.shift(1)`, with the first value 0
- [x] Gross return with fills at the open:

  ```python
  prev_position = position.shift(1).fillna(0)
  gap_return = (open_ / close.shift(1) - 1).fillna(0)  # previous close -> this open
  bar_return = close / open_ - 1                       # this open -> this close
  gross = (1 + prev_position * gap_return) * (1 + position * bar_return) - 1
  ```

- [x] `net = gross - turnover * cost_rate`, where turnover is the absolute change in position and includes the first entry
- [x] `equity = (1 + returns).cumprod()`
- [x] Test: the engine matches this hand example, at 10 bps per side:

  | Bar | Open | Close | Signal | Position | Gross | Net |
  |---|---|---|---|---|---|---|
  | 1 | 100 | 100 | 0 | 0 | 0% | 0% |
  | 2 | 100 | 105 | 1 | 0 | 0% | 0% |
  | 3 | 100 | 110 | 1 | 1 | +10% | +9.9% |
  | 4 | 110 | 99 | 0 | 1 | -10% | -10% |
  | 5 | 108.9 | 100 | 0 | 0 | +10% | +9.9% |

  Total: **+8.90% gross, +8.70% net**. Bar 5 has position 0 but still earns +10%, because you hold until its open (108.9).
- [x] Test: without the shift, the same example gives +10% gross. The difference is lookahead bias
- [x] Test: with zero cost, net equals gross
- [x] Test: changing a future price does not change any earlier result

### Step 5: Trades and metrics (`engine.py`, `metrics.py`)
- [x] Trades list: entry and exit time and open price, gross and net return, bars held. A trade still open on the last bar is kept and marked "open"
- [x] Cumulative return: `equity.iloc[-1] - 1`
- [x] Daily equity: `equity.resample("1D").last()`. The first day is measured from a starting equity of 1
- [x] Sharpe from daily returns: `mean / std * sqrt(365)`, or NaN if the standard deviation is 0
- [x] Max drawdown: lowest value of `daily equity / running peak - 1`, with the peak starting at 1
- [x] Tests: hand examples for each metric and for closed, open and no trades

### Step 6: Settings, stages and files (`config.py`, `stages/`, `save.py`, `main.py`)
- [x] `load_config()` reads `setting.yaml`, and `--set KEY=VALUE` changes one value for one run
- [x] `main.py` runs the stages `data`, `backtest`, `plot` or `all`
- [x] The `backtest` stage computes the signal on the full history, then cuts to the period. It runs Buy & Hold with the same dates and costs
- [x] `save.py` names each run and writes its result, trades, summary and figures to `reports/`

### Step 7: Charts (`plotting/`)
- [x] Candles with buy and sell markers, plus SMA lines or an RSI panel
- [x] Equity on a log scale (strategy gross, strategy net, Buy & Hold) with drawdown below
- [x] Signal charts for SMA and RSI saved on `1h`
- [x] Signal charts for SMA and RSI saved on `1d`, and the signals look right

### Step 8: Default runs and lookahead demo (train only)
- [x] SMA 20/50, RSI 14/30/70 and Buy & Hold on `1h`: results and trades saved in `reports/`
- [x] Summary file for RSI on `1h`
- [x] The same three on `1d`, saved in `reports/`
- [ ] Lookahead demo saved: SMA 20/50 on `1h` with `engine.shift=0` against shift 1 (no `shift0` file in `reports/` now, so run the last command below)

Commands for the open items in steps 7 and 8:

```powershell
python main.py backtest --set strategy=rsi
python main.py backtest plot --set data.data_frequency=1d
python main.py backtest plot --set strategy=rsi --set data.data_frequency=1d
python main.py backtest --set engine.shift=0
```

Values the engine gives now:

| Timeframe | Run | Cum. return gross | Cum. return net | Sharpe gross | Sharpe net | Max DD net | Buys + sells |
|---|---|---|---|---|---|---|---|
| `1h` | Buy & Hold | 116% | 115% | 0.61 | 0.61 | -76.6% | 1 |
| `1h` | SMA 20/50, shift 1 | 312% | **3.7%** | 0.90 | 0.26 | -70.1% | 919 |
| `1h` | SMA 20/50, shift 0 (wrong) | 1,423% | 284% | 1.52 | 0.87 | -52.5% | 919 |
| `1h` | RSI, shift 1 | -70% | -80% | -0.24 | -0.43 | -81.7% | 279 |
| `1h` | RSI, shift 0 (wrong) | -99.8% | -99.9% | -2.47 | -2.66 | -99.9% | 279 |
| `1d` | Buy & Hold | 118% | 117% | 0.61 | 0.61 | -76.6% | 1 |
| `1d` | SMA 20/50, shift 1 | 373% | 348% | 0.95 | 0.93 | -58.6% | 35 |
| `1d` | SMA 20/50, shift 0 (wrong) | 428% | 402% | 1.00 | 0.98 | -54.5% | 35 |
| `1d` | RSI, shift 1 | -28% | -29% | 0.07 | 0.06 | -50.4% | 11 |
| `1d` | RSI, shift 0 (wrong) | -79% | -80% | -0.44 | -0.45 | -80.4% | 11 |

- On `1h`, 919 trades at 15 bps turn SMA's 312% gain into almost nothing. That is why models are chosen on net results.
- Use SMA for the demo. RSI buys just after a fall, so without the shift it also takes that bar's loss, and lookahead makes it look worse.

### Step 9: Search code (`sweep.py`, `stages/sweep.py`)
- [x] Send my mentor the matrices and selection rule (section 2) and the questions in section 6
- [x] Replace the `sweep` block in `setting.yaml`. Each range is first value, last value, step, and the last value is included:

  ```yaml
  sweep:
    min_round_trips: 15
    sma:
      data_frequency: [15m, 30m, 1h, 4h, 1d]
      fast: [2, 100, 1]
      slow: [3, 200, 1]
      window: [5, 10]          # steps each way: fast, slow
    rsi:
      data_frequency: [15m, 30m, 1h, 4h, 1d]
      period: [2, 30, 1]
      buy_below: [10, 40, 1]
      sell_above: [60, 90, 1]
      window: [2, 2, 2]        # steps each way: period, buy_below, sell_above
  ```

- [x] Add `round_trips` (number of entries) and `time_invested` (average position) to `summarize()`, with tests
- [x] `run_sma_sweep(prices, fasts, slows, start, end, cost_rate)`, for one timeframe:

  ```python
  for fast, slow in product(fasts, slows):         # from itertools
      if fast >= slow:
          continue
      signal = SMACrossover(fast, slow).generate_signals(prices)     # full history first
      result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
      rows.append({"fast": fast, "slow": slow, **summarize(result)})
  ```

- [x] `run_rsi_sweep(prices, periods, buy_belows, sell_aboves, start, end, cost_rate)`: the same loop with three parameters, also for one timeframe. The stage calls both functions once per timeframe
- [x] Test: one row of each sweep equals a single run of the engine (SMA 20/50 and RSI 14/30/70)
- [x] The `sweep` stage always uses `cfg["periods"]["train"]`, never `run_period`, and saves one file per matrix as soon as it finishes
- [x] Add `sweep` to `main.py`, but not to `all`
- [x] Trial run on a small matrix: `fast` 19-21, `slow` 49-51, `1h`

### Step 10: Run the search on train
- [x] Five SMA tables with 14,751 rows each and five RSI tables with 27,869 rows each in `reports/sweeps/`
- [x] SMA heatmaps (`plotting/heatmaps.py`): one per `data_frequency`, `fast` against `slow`, coloured by net Sharpe
- [x] RSI heatmaps: one figure per `data_frequency`, with one small panel per `period` (29 panels), `buy_below` against `sell_above`
- [x] One colour scale for all heatmaps of a strategy, centred on 0

### Step 11: Choose the models
- [x] `cluster_scores(matrix, window)` in `score.py`. `matrix` holds net Sharpe, with NaN for invalid or dropped models:

  ```python
  shape = [2 * steps + 1 for steps in window]              # (5, 10) -> 11 x 21
  axes = tuple(range(-len(shape), 0))                      # the window's own axes
  windows = np.lib.stride_tricks.sliding_window_view(matrix, shape)
  scores = windows.mean(axis=axes) - windows.std(axis=axes)
  ```

  One NaN makes the whole window NaN, which is rule 3. The same code works for RSI's three parameters. `scores[0, 0]` belongs to the model in the **middle** of the first window, `matrix[5, 10]`, not to `matrix[0, 0]`.
- [x] Test it on a small matrix worked out by hand, including one window with a NaN
- [x] Apply the selection rule and mark each chosen model and its window on the heatmap
- [x] Write both choices in the log with score, average and std, then **commit**. The commit time proves the choice came before the test run

### Step 12: Final result, Case 1
- [x] Add a `final` block to `setting.yaml` with every model in the final result table (5 models). The classic parameters use the `data_frequency` of the chosen model of the same strategy
- [x] Test: the `final` block matches `chosen_sma.csv` and `chosen_rsi.csv`, and the classic models use the chosen model's timeframe
- [x] `stages/final.py` has only `run(cfg)` and calls existing functions, no new ones. It computes each signal on the full history, then runs train (for net Sharpe) and test, and saves `reports/summary/final_case1_summary.csv`. Like `sweep`, it is in `main.py` but stays out of `all`
- [x] Run **once** on test. The planned practice run with test dates inside train was skipped; instead, the train Sharpe column was checked against the sweep tables and matches (1.21, 0.47, 0.53, -0.60)
- [x] Equity and drawdown chart on test for each chosen model: `final_sma_4h_test_equity.png`, `final_rsi_15m_test_equity.png`
- [x] Fill in the final result table in section 1. Git ignores the `.csv`, so this is the copy that is kept
- [ ] Write the final result in the log, then **commit**

### Step 13: Notebooks (`01_sma.ipynb`, `02_rsi.ipynb`)
Import from `src/` and don't copy engine code. Both use this outline:

1. The idea, the rule and the parameters
2. Data and assumptions, including costs
3. Signals on a price chart
4. Default run against Buy & Hold, with equity and drawdown
5. Lookahead demo
6. Search: heatmaps, stable cluster, chosen model
7. **Final result**, and train against test
8. Analysis and limitations

- [ ] Both notebooks run from top to bottom with *Restart Kernel and Run All*
- [ ] The analysis answers these questions:
  - Does the chosen model beat Buy & Hold on test? Does it beat the classic parameters? If not, why not?
  - Are the good models next to each other in the heatmap, or scattered? Is the cluster in the same place on every timeframe?
  - How does the timeframe change the number of trades and the gap between gross and net?
  - Is the drawdown smaller than Buy & Hold, and is it worth any lost return?
  - Are there enough trades to trust the result?
  - What happens to net Sharpe at 30 and 50 bps?
  - 2023-2024 was mostly a rising market. How does that affect a strategy that is sometimes out of the market?

### Step 14: README and report
- [ ] README: add the `sweep` and `final` stages, the final result table and the limitations
- [ ] `reports/report.tex`: new matrices, selection rule and final result table in Case 1. Describe Case 2 as planned work
- [ ] Every number in the README, report and notebooks matches the output

### Step 15: Review and hand-in
- [ ] A fresh clone works using only the README, and `pytest` passes there
- [ ] No data files or secrets are committed
- [ ] The log is up to date
- [ ] You can answer the questions in section 7 without notes
- [ ] `local` is merged into `main` on GitHub

## 6. Later: Case 2 and topics to learn

Don't start building this until the Case 1 final result is in the log.

### Case 2: rolling optimization (walk-forward)

My mentor's point: when the data changes, the good cluster moves, so the parameters should move with it. The method is rolling optimization.

Split the data of one timeframe into chunks of **10,000 candles**. Each round uses three chunks in a row:

```
chunk:    1      2      3      4      5
round 1: [ IS ][ OOS ][LIVE]
round 2:        [ IS ][ OOS ][LIVE]
round 3:               [ IS ][ OOS ][LIVE]
result:                [ L3 ][ L4 ][ L5 ]   joined into one equity curve
```

1. **IS (in-sample):** score the whole matrix and choose the best model with the same rule as Case 1.
2. **OOS (out-of-sample):** a filter. The chosen model must also pass on data it was not chosen from.
3. **Live:** trade the model that passed, with nothing changed. **Only live results count.**
4. Move forward one chunk and repeat. Each round is independent: it doesn't use anything chosen in an earlier round.

The final result is the live chunks joined into one equity curve, against Buy & Hold on the same dates.

One rule stays: **a chunk is never traded with parameters chosen or filtered on that same chunk.** That would be lookahead. The OOS chunk is used for the decision, so it is no longer clean. That is why the result comes only from the third chunk.

What 10,000 candles means from 2018-08-01 to 2024-12-31, with chunks counted back from the last candle of 2024 (approximate, data gaps not counted):

| Timeframe | One chunk | Chunks | Live chunks | Live from |
|---|---|---|---|---|
| `15m` | ~104 days | 22 | 20 | ~Apr 2019 |
| `30m` | ~208 days | 11 | 9 | ~Nov 2019 |
| `1h` | ~417 days | 5 | 3 | ~Jul 2021 |
| `4h` | ~4.6 years | 1 | 0 | not possible |
| `1d` | ~27 years | 0 | 0 | not possible |

Chunks don't line up across timeframes, so each timeframe runs its own walk-forward. Case 1 chooses across all 5 timeframes; Case 2 doesn't.

To decide before running it:

| Decision | Suggestion | Why |
|---|---|---|
| Where chunks start | Count back from the last candle of 2024 | The last live chunk ends on the last date. The leftover candles at the start are not used |
| `4h` and `1d` | Leave them out of Case 2 | Fewer than 30,000 candles, so not even one round |
| OOS filter | Pass if OOS net Sharpe > 0 | Simple, and written down before the run |
| Model fails the filter | Stay in cash for that live chunk | Going down the IS ranking until one passes would turn OOS into a second choice |
| `min_round_trips` per chunk | About 4 (15 × 10,000 / 38,700 `1h` candles in train) | The Case 1 rule, scaled to a shorter period |
| Live run | Run the engine on each live chunk on its own, then join the equity curves | Rounds are independent |
| Speed | Run every model once on all data and save net Sharpe for each chunk | One sweep per timeframe, not one per round |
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
2. ~~In Case 2, how much past data should each choice use?~~ Answered: 10,000 candles per chunk, IS → OOS filter → live, each round independent. Still to ask: drop `4h` and `1d`? If the model fails the OOS filter, stay in cash or take the next best?
3. Is Case 2 expected by 26 Dec, or can it come after Phase 1?

## 7. Questions your mentor may ask

1. Where could lookahead enter this project, and how do you prove it doesn't?
2. Why multiply by √365 here and not √252? Why use daily returns even for hourly bars?
3. Why is cost charged on the change in position, not on the position?
4. What does a Sharpe of 0.9 mean? What does it hide?
5. Why can RSI be below 30 while the price keeps falling?
6. Which strategy is momentum/trend following, and which is mean reversion?
7. Which of your assumptions is least realistic?
8. You tested 213,100 models. How do you know the best one isn't just lucky?
9. What is a stable cluster, and why not choose the model with the highest Sharpe?
10. Why can't you choose the model on the test period?
11. Why is SMA 20/50 on `1h` a different strategy from SMA 20/50 on `1d`?
12. Why might SMA 20/50 beat your chosen model on the test period?
13. Why does the engine do the shift, and not the strategies?
14. Why are there gaps in the data, and why fill them with the last close?
15. What is survivorship bias, and does it affect this project? (Bitcoin is itself a survivor: many other coins went to zero)
16. Why don't stock splits and dividends matter here? What are crypto's equivalents? (Forks, token swaps, delistings)

## 8. Daily log template

```
## YYYY-MM-DD (Day N)
Done:
Difficulties:
Questions:
Next:
```

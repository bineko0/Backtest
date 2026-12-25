# Phase 1 Plan: RSI and SMA Backtest

The goal is a **final result** for each strategy: how well it works after costs, compared with Buy & Hold. There are two cases.

| Case | How the parameters are chosen | Final result | Status |
|---|---|---|---|
| **1. Fixed** | Once, from the train period | One run on the test period (2023-2024) | **Done** 22 Dec, section 1 |
| **2. Rolling** | Again every chunk of 10,000 candles: IS chooses, OOS filters | Live chunks joined, up to 31 Dec 2024 | **Now**, section 6 |

Case 1 is finished and in the log. What is left of it is the write-up and hand-in, all in Step 13. Case 2 is the new phase, Steps 14-22: two steps to prepare the branch (multicore search, remove Case 1-only code), then the rolling optimization itself.

`local` is now for Case 2 only. Case 1's code stays complete on `main` and on the frozen branch `Finish-Choose-Once`. Step 13 needs that code, so do it on a branch made from `main`, or before Step 15 deletes it from `local`.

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
| 6. Final result, Case 2 | Each walk-forward's live chunks are joined and compared with Buy & Hold on the same dates (section 6) |

Also due: a before/after lookahead example, a documented repo, and daily logs.

### The final result table (Case 1)

| Model | Net Sharpe, train | Net Sharpe, test | Cum. return, gross | Cum. return, net | Max DD, net | Round trips | Time invested |
|---|---|---|---|---|---|---|---|
| SMA, chosen (14/190, `4h`) | 1.21 | 1.70 | 246% | 224% | -30.8% | 21 | 62% |
| RSI, chosen (21/38/83, `15m`) | 0.53 | 1.81 | 370% | 341% | -24.8% | 22 | 97% |
| SMA, default (20/50, `1h`) | 0.26 | 0.85 | 220% | 65% | -36.0% | 222 | 55% |
| RSI, default (14/30/70, `1h`) | -0.43 | 0.25 | 29% | 6% | -23.8% | 65 | 44% |
| Buy & Hold (`1h`) | 0.61 | **2.02** | 466% | 465% | -26.2% | 1 | 100% |

Every column after the first Sharpe is measured on test. The main number is **net Sharpe on test, compared with Buy & Hold**. The other columns explain it. The test columns come from `python main.py final`, which saves `reports/final/final_test_summary.csv`. The train Sharpes of the chosen models come from `reports/final/<sma|rsi>/*_train_summary.csv`. Those of the defaults and Buy & Hold come from the Step 8 summaries in `reports/summary/`, because the final stage runs the defaults on test only.

- Both chosen models lose to Buy & Hold on test (net Sharpe 1.70 and 1.81 against 2.02), but both beat the defaults (0.85 and 0.25). So the search did better than the default parameters.
- 2023-2024 was a strong rising market (Buy & Hold +465%). A long-or-flat strategy only gains on Buy & Hold by being out during falls, so time out of the market mostly cost return here.
- Costs: SMA 20/50 on `1h` makes 222 round trips, and costs turn its +220% gross into +65% net.
- Every model has a higher Sharpe on test than on train, Buy & Hold included. The test market was easier; the strategies did not get better. On train, which includes the falls of 2018 and 2022, SMA chosen beat Buy & Hold (1.21 against 0.61).

The defaults are SMA 20/50 and RSI 14/30/70, the standard parameters used everywhere else in this project. My mentor suggested SMA 20/50, 34/89 and 50/200, pairs some traders use because they have held up in many market conditions. I kept only 20/50, decided before the test run. The defaults are not chosen from our data, so they show whether the search was worth doing.

The first run (22 Dec, Day 6 log) put the defaults on the chosen model's timeframe: SMA 20/50 on `4h` (test net Sharpe 1.38) and RSI 14/30/70 on `15m` (-0.19). The stage now runs them on the project default, `1h`. The chosen models were not changed, and their numbers are the same in both runs.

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

The window size and the "average − std" score are our own choices. My mentor answered on 22 Dec: they usually use k-means clustering, and other methods are fine to try. They also don't trade one model: they take the most stable area and run 5-10 models from it, weighted by correlation. Case 1 had already run on test with the rule above, so it stays as it is: changing the rule after seeing the test result would make the test unfair. Case 2 follows my mentor: k-means to find the stable cluster, 5 models from it weighted by correlation, and a decay check on OOS (section 6). Write down any change to the matrix, dates or rule **before** running the search. If you change the model after seeing the test result, the test period is no longer a fair test.

## 3. Structure and workflow

```
main.py              the only file you run: python main.py data | backtest | plot | all | sweep | heatmap | choose | final
                     | rolling_sweep | rolling_choose | rolling_plot | rolling_live | rolling_live_plot
                     (sweep, heatmap, choose and final are deleted in Step 15)
setting.yaml         every parameter (data, periods, strategy, costs, shift, plot, sweep grids, final models, rolling rules)
src/
  config.py          load_config(): setting.yaml -> dict, with --set KEY=VALUE overrides
  data_loader.py     download from Binance at any timeframe, cache, check
  strategies.py      Strategy base class, SMACrossover(fast, slow), RSIStrategy, BuyAndHold, STRATEGIES (name -> class)
  costs.py           CostModel (fee, half-spread, slippage)
  engine.py          signal -> position -> PnL -> trades
  metrics.py         cumulative return, Sharpe, drawdown, one summary row per run
  save.py            file names, read and write everything in reports/
  sweep.py           make the SMA and RSI models, run them on many cores (Step 14), drop rare models
  rolling.py         (Steps 17-18) chunks, rounds, every model on every chunk
  choose.py          (Step 19, 19b) k-means on parameters + net Sharpe scaled to 0-1, choose k (prediction strength), choose the stable cluster, pick the set
                     (was score.py: Case 1's window score is deleted in Step 19, then the file renamed)
  after_choose.py    (Step 19) trade a chosen set on one chunk: rerun its models, close out the last bar, correlation weights, combine them with their weights, OOS decay check
  run.py             (Step 19) run_round: one round from IS to OOS: choose the cluster and the set, weights, decay check
  live.py            (Step 20) trade each round's live chunk (its set, or cash), join the live chunks into one result
  compare.py         (Step 20) the joined live result against Buy & Hold on the same dates: whole live span and 2023-2024
  plotting/
    style.py         dark theme and figure size, shared by every chart
    candles.py       candlestick chart
    signals.py       buy/sell markers, SMA lines, RSI panel
    equity.py        equity gross/net/Buy & Hold, drawdown below (Case 2's live chart uses it too)
    heatmaps.py      sweep heatmaps, one colour scale per strategy (deleted in Step 15)
    marks.py         star on the chosen model, box around its window (deleted in Step 15)
    rolling.py       (Step 19) per round: decay, the set's parameters, chosen k, block Sharpes, clusters, prediction strength
    live.py          (Step 21) chunk edges and cash chunks on the live equity chart, live Sharpe per round
  stages/            one file per stage, each has only run(cfg)
    data.py          load or download prices
    backtest.py      one strategy through the engine -> reports/results/, reports/trades/
    plot.py          candles + signals -> reports/figures/
    sweep.py         both searches, train only -> reports/sweeps/ (deleted in Step 15)
    heatmap.py       one heatmap per sweep table -> reports/figures/ (deleted in Step 15)
    choose.py        score, choose and mark one SMA and one RSI model -> reports/sweeps/, reports/figures/ (deleted in Step 15)
    final.py         chosen models on train and test, defaults and Buy & Hold on test -> reports/final/ (deleted in Step 15)
    rolling_sweep.py (Step 18) every model on every chunk -> reports/rolling/sweeps/
    rolling_choose.py (Step 19) choose on IS, filter on OOS, one row per round -> reports/rolling/
    rolling_plot.py  (Step 19) charts of the choices -> reports/rolling/figures/
    rolling_live.py  (Step 20) trade the live chunks, join, compare with Buy & Hold -> reports/rolling/
    rolling_live_plot.py (Step 21) live equity and IS -> OOS -> live charts -> reports/rolling/figures/
tests/               one test file per module
notebooks/           (Step 13, on `main`) 01_sma.ipynb, 02_rsi.ipynb; (Step 22) 03_rolling.ipynb
reports/
  figures/           saved charts
  results/           bar-by-bar result per run
  trades/            trades list per run
  summary/           metrics per run
  sweeps/            one table per matrix, and the chosen models (deleted in Step 15)
  final/             Case 1: final_test_summary.csv, and sma/ and rsi/ with summary, trades and charts per period (deleted in Step 15)
  rolling/           Case 2: sweeps/ (Step 18); choices and sets per round (Step 19); live per round, equity/, live_summary.csv (Step 20); figures/
  report.tex         written report
logs/LOG.md          daily log
```

Two rules keep this easy to find and check:

- **Modules in `src/` only define functions and classes.** Importing them runs nothing. No `if __name__ == "__main__":` blocks. Each module has one job, the one written next to it above. Work with a new job goes into a new module, so no file keeps growing.
- **Stages run things, and nothing else.** A stage has only `run(cfg)`. It reads its values from `cfg` (that is, `setting.yaml`), loops over timeframes, strategies or rounds, calls the modules and saves to `reports/`. It defines no functions of its own: any logic it needs goes into a module in `src/`, with a test. Nothing is hard-coded in a stage. The YAML keys are spelled like the function arguments, so `SMACrossover(**cfg["sma"])` and `CostModel(**cfg["costs"])` need no translation.

Case 2 runs as five stages, in this order. Each reads only the prices and the files that the stages before it saved, so a later stage can be rerun without the slow ones. Every stage reads and writes through `save.py`. `<walk>` is one walk-forward, `<sma|rsi>_<tf>`, for example `rsi_15m`.

| Stage | Step | Calls | Reads | Writes, in `reports/rolling/` |
|---|---|---|---|---|
| `rolling_sweep` | 18 | `rolling.py`, `sweep.py` | prices | `sweeps/<walk>.csv` |
| `rolling_choose` | 19 | `rolling.py`, `run.py` (which calls `choose.py` and `after_choose.py`) | prices, `sweeps/` | `choices_<walk>.csv`, `sets_<walk>.csv` |
| `rolling_plot` | 19 | `choose.py`, `plotting/rolling.py` | `sweeps/`, choices, sets | `figures/`: clusters, strength, decay, set_params, blocks |
| `rolling_live` | 20 | `rolling.py`, `live.py` (which calls `after_choose.py`), `compare.py` | prices, choices, sets | `live_<walk>.csv`, `equity/`, `live_summary.csv` |
| `rolling_live_plot` | 21 | `plotting/live.py`, `plotting/equity.py`, `plotting/rolling.py` | `live_<walk>.csv`, `equity/`, choices | `figures/`: live, live_decay |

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
Final:  run the chosen models once on test         -> FINAL RESULT, Case 1
Rolling: every model on every chunk -> per round: choose a weighted set of 5-10 models on IS, check for decay on OOS, trade live
         -> live chunks joined -> FINAL RESULT, Case 2
```

**Only the engine shifts.** Strategies return the unshifted signal. If both shift, trades are a bar late; if neither does, you have lookahead.

Repeat this loop for each step:

1. Write down the input, the output and one small example worked out by hand.
2. Turn that example into a test.
3. Write the code until the test passes.
4. Explain each line aloud without help. Rewrite or look up anything you can't explain, including AI-written code.
5. Commit on `local` and add a log entry.

## 4. Timeline

The steps are in sections 5 and 6.

| Day | Date | Steps | Status |
|---|---|---|---|
| 1-4 | Wed 16 - Sat 19 Dec | 1-8: data, strategies, engine, metrics, charts, default runs | Done, except the lookahead demo (moved to 13) |
| 5 | Mon 21 Dec | 9: search code, 10: heatmap code | Done |
| 6 | Tue 22 Dec | 10: run the search, 11: choose, 12: **final result, Case 1** | Done, one day ahead of plan |
| 7 | Wed 23 Dec | 13: lookahead demo, notebooks | |
| 8 | Thu 24 Dec | 13: README, report, review, merge into `main` | |
| 9 | Fri 25 Dec | 14: multicore search, 15: remove Case 1-only code, 16: Case 2 rules | |
| 10 | Sat 26 Dec | 17: chunks, 18: rolling sweep code and full run | |
| After | Mon 28 Dec on | 19: choose per round, 20: live run, 21: analysis, 22: write-up of Case 2 | Depends on my mentor's answer to question 3 in section 7 |

If you fall behind, Step 13 comes first: Case 1 must be handed in complete before Case 2 takes any time. In Case 2, cut `15m` first (the slowest), never the OOS filter, the costs or the tests. Decide any cut before running, not after seeing results.

## 5. Step by step (Case 1)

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
- [ ] Lookahead demo saved: SMA 20/50 on `1h` with `engine.shift=0` against shift 1. No `shift0` file is in `reports/` now; done in Step 13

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
- [x] Send my mentor the matrices and selection rule (section 2) and the questions in section 7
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
- [x] Write both choices in the log with score, average and std, then **commit** (`10c31c0`). The commit time proves the choice came before the test run

  | Strategy | Timeframe | Parameters | Net Sharpe, train | Window average | Window std | Score |
  |---|---|---|---|---|---|---|
  | SMA | `4h` | `fast` 14, `slow` 190 | 1.21 | 1.115 | 0.090 | 1.026 |
  | RSI | `15m` | `period` 21, `buy_below` 38, `sell_above` 83 | 0.53 | 0.479 | 0.064 | 0.415 |

### Step 12: Final result, Case 1 (`stages/final.py`)
- [x] `final` block in `setting.yaml` lists the two chosen models: `label`, `strategy`, `data_frequency` and the strategy's own parameters. The defaults are not in it: they come from the `sma` and `rsi` blocks, on `data.data_frequency` (`1h`)
- [x] Test `test_final_block_matches_chosen_models`: the block has the rows "SMA, chosen" and "RSI, chosen" in that order, and their parameters equal `chosen_sma.csv` and `chosen_rsi.csv`
- [x] `stages/final.py`, `run(cfg)`:
  1. For each chosen model: compute the signal on the full history (warm-up included), then cut it to train and to test
  2. On each period, run the model and Buy & Hold, and save summary, trades, equity chart and signal chart in `reports/final/<sma|rsi>/`, named like `sma_14_190_4h_test_equity.png`
  3. Run default SMA, default RSI and Buy & Hold on test at `1h`
  4. Save one table on test, defaults first, then the chosen models: `reports/final/final_test_summary.csv`
- [x] New helpers only where needed: `file_name`, `backtest_period` and `plot_signals` in `final.py`; `save_final_csv` and `save_final_figure` in `save.py`. Like `sweep`, the stage is in `main.py` but stays out of `all`
- [x] Run **once** on test. The planned practice run with test dates inside train was skipped; instead, the train Sharpe of the chosen models was checked against the sweep tables and matches (1.21 and 0.53)
- [x] Equity, drawdown and signal charts on train and test for each chosen model, 8 charts in `reports/final/sma/` and `reports/final/rsi/`
- [x] Fill in the final result table in section 1. Git ignores the `.csv`, so this is the copy that is kept
- [x] Write the final result in the log, then **commit**
- [ ] The Day 6 log table still shows the first run's defaults (`4h` and `15m`). Add a line to the log with the `1h` defaults from section 1, so the log and the CSV agree

### Step 13: Wrap-up of Case 1 (notebooks, README, report, hand-in)

Notebooks `notebooks/01_sma.ipynb` and `02_rsi.ipynb` import from `src/` and read the saved files in `reports/`. They don't copy engine code or rerun the search. Both use this outline:

1. The idea, the rule and the parameters
2. Data and assumptions, including costs
3. Signals on a price chart
4. Default run against Buy & Hold, with equity and drawdown
5. Lookahead demo
6. Search: heatmaps, stable cluster, chosen model
7. **Final result**, and train against test
8. Analysis and limitations

- [ ] Lookahead demo from Step 8: `python main.py backtest --set engine.shift=0`, saved, and shown in notebook section 5
- [ ] Both notebooks run from top to bottom with *Restart Kernel and Run All*
- [ ] The analysis answers these questions:
  - Does the chosen model beat Buy & Hold on test? Does it beat the defaults? If not, why not?
  - Are the good models next to each other in the heatmap, or scattered? Is the cluster in the same place on every timeframe?
  - How does the timeframe change the number of trades and the gap between gross and net?
  - Is the drawdown smaller than Buy & Hold, and is it worth any lost return?
  - Are there enough trades to trust the result?
  - What happens to net Sharpe at 30 and 50 bps?
  - 2023-2024 was mostly a rising market. How does that affect a strategy that is sometimes out of the market?
- [ ] README: add the `sweep`, `heatmap`, `choose` and `final` stages, the final result table and the limitations
- [ ] `reports/report.tex`: matrices, selection rule and the final result table of Case 1. Describe Case 2 as the next phase
- [ ] Every number in the README, report, notebooks and log matches `reports/final/final_test_summary.csv`
- [ ] A fresh clone works using only the README, and `pytest` passes there
- [ ] No data files or secrets are committed
- [ ] The log is up to date, and you can answer the questions in section 8 without notes
- [ ] `local` is merged into `main` through a pull request on GitHub

## 6. New phase: rolling optimization (Case 2)

This phase is built on `local`, which is now for Case 2 only. Steps 14 and 15 prepare the branch; Steps 16-22 are the rolling optimization.

### Step 14: Run the search on many cores (`sweep.py`)

The Case 1 search ran on one core and took about 1 hour 40 minutes. This PC has 20 logical cores. Models don't depend on each other, so they can run at the same time in separate processes. Case 2 runs every model on every chunk, so it needs this most. Do this step while the Case 1 `sweep` stage and its saved tables still exist, so the new code can be checked against them.

- [x] `make_sma_models(fasts, slows)` and `make_rsi_models(periods, buy_belows, sell_aboves)`: the list of strategy objects of one matrix. They take the loops out of `run_sma_sweep` and `run_rsi_sweep`:

  ```python
  def make_sma_models(fasts, slows):
      return [SMACrossover(fast, slow) for fast, slow in product(fasts, slows) if fast < slow]

  def make_rsi_models(periods, buy_belows, sell_aboves):
      return [RSIStrategy(period, buy_below, sell_above)
              for period, buy_below, sell_above in product(periods, buy_belows, sell_aboves)]
  ```

- [x] `run_parallel(job, strategies, n_jobs)`: `job(strategy)` for every model, spread over `n_jobs` processes, with the results in the same order as `strategies`:

  ```python
  from concurrent.futures import ProcessPoolExecutor

  def run_parallel(job, strategies, n_jobs):
      if n_jobs == 1:
          return [job(strategy) for strategy in strategies]       # no pool: easier to debug
      chunksize = max(1, len(strategies) // (n_jobs * 4))         # about 4 batches per process
      with ProcessPoolExecutor(max_workers=n_jobs) as pool:
          return list(pool.map(job, strategies, chunksize=chunksize))
  ```

- [x] `job` is `run_model` with everything except the strategy filled in: `partial(run_model, prices=prices, start=start, end=end, cost_rate=cost_rate)` (`partial` is from `functools`). Each process needs its own copy of `prices`. With `chunksize`, the copy is sent once per batch of models, not once per model
- [x] Two Windows rules, written in the docstring:
  - Windows starts each process as a fresh Python that imports `main.py` again. The pool must only start from code under `if __name__ == "__main__":`, which `main.py` already has
  - `job` must be a function defined at the top of a module, such as `run_model`. A `lambda`, or a function defined inside a test, can't be sent to another process
- [x] Add `n_jobs: 18` to the `sweep` block: 20 logical cores minus 2, so the PC stays usable while it runs
- [x] The `sweep` stage builds the models and calls `run_parallel`, then `pd.DataFrame(rows)`. Delete `run_sma_sweep` and `run_rsi_sweep`
- [x] Tests: rewrite the sweep tests for the new functions (the hand example, and one row equals a single run). Add a test that `n_jobs=2` gives the same table as `n_jobs=1` on a small matrix of made-up prices. `make_sma_models` and `make_rsi_models` give 14,751 and 27,869 models from `setting.yaml`
- [x] Check on real data: rerun SMA on `4h` (4 minutes on one core) and compare with the saved `reports/sweeps/sma_4h.csv` using `pd.testing.assert_frame_equal`. The tables must be equal
- [x] Time SMA `4h` with `n_jobs` 1, 6, 12 and 18, and write the times here. Expect less than an 18× speed-up: starting processes and sending `prices` take time, and logical cores are not all full cores
  | n_jobs | Time | Speed-up |
  |---|---|---|
  | 1  | 62s | 1× |
  | 6  | 17s | 3.6× |
  | 12 | 14s | 4.4× |
  | 18 | 16s | 3.9× |

### Step 15: Remove the code only Case 1 needs

Case 1 stays complete on `main` and on `Finish-Choose-Once`, so nothing is lost: anything deleted here can be read back from there. Keep the code both cases share. Delete what only Case 1 uses.

| Where | Keep (Case 2 uses it) | Delete (only Case 1 uses it) |
|---|---|---|
| `src/` modules | `config`, `data_loader`, `strategies`, `costs`, `engine`, `metrics` | |
| `sweep.py` | `expand_range`, `run_model`, `make_sma_models`, `make_rsi_models`, `run_parallel`, `drop_rare_models` | `to_matrix` (only the heatmaps use it) |
| `score.py` | `cluster_scores`, `score_models` (Step 19 deletes them later: k-means replaces the window) | `choose_model`: it compares the 5 timeframes, and Case 2 chooses within one |
| `save.py` | `make_name`, `save_to_csv`, `load_result`, `save_summary`, `finish_figure` | `save_sweep`, `load_sweep`, `save_final_csv`, `save_final_figure`, `FINAL_DIR` |
| `plotting/` | `style`, `candles`, `signals`, `equity` | `heatmaps.py`, `marks.py` |
| `stages/` | `data`, `backtest`, `plot`: one model on any period, useful to check a live chunk by eye | `sweep.py` (train only; `rolling_sweep` replaces it), `heatmap.py`, `choose.py`, `final.py` |
| `main.py` | `data`, `backtest`, `plot`, `all` | `sweep`, `heatmap`, `choose`, `final` |
| `setting.yaml` | `data`, `periods`, `run_period`, `plot`, `strategy`, `sma`, `rsi`, `costs`, `engine`; in `sweep` the grids, `window` and `n_jobs` | `final`; `sweep.min_round_trips` and `sweep.*.data_frequency` (Case 2 sets its own in `rolling`) |
| `tests/` | the tests of everything kept | `test_heatmaps.py`, `test_marks.py`, `test_final_block_matches_chosen_models`, `test_choose_model_compares_timeframes`, `test_save_sweep_writes_one_row_per_model`, `test_to_matrix_matches_hand_example` |
| `reports/` | `report.tex` (rewritten for Case 2 in Step 22); the default runs, which `python main.py all` writes again | `final/`, `sweeps/`, `figures/heatmap_*` |

- [x] Step 14 is done first: its check needs the Case 1 `sweep` stage and `reports/sweeps/`
- [x] Before deleting a function, search for its name to see what still uses it
- [x] Delete what the table lists
- [x] Keep sections 1-5 of this plan: they record the Case 1 rules that Case 2 reuses
- [x] README: remove the deleted stages, and say that Case 1 lives on `main`
- [x] `pytest` passes, and `python main.py all` still runs
- [x] A search for `final`, `choose_model`, `heatmap`, `marks` and `load_sweep` in `src/`, `tests/`, `main.py` and `setting.yaml` finds nothing left over
- [x] **Commit** the deletion as one commit ("Remove Case 1-only code"), so it is easy to read back

### The idea

Case 1 chose one model on 2018-2022 and kept it for 2023-2024. My mentor's point: when the market changes, the good cluster moves, so the parameters should move with it. Case 2 tests that by choosing again and again, each time on recent data only. The method is rolling optimization (walk-forward).

**The goal of each choice, from my mentor (22 Dec): not the parameters with the best metric, but the most stable area.** Their method has two steps, in this order:

1. **Choose** the most stable cluster (they usually use k-means; other methods are fine to try).
2. **Weight** the 5-10 parameter sets taken from it by the correlations of the strategies in the cluster. Correlation is used only to weight, not to choose the cluster.

My mentor didn't define "stable", so this is my default (*): stability is the first criterion and a high Sharpe comes second, and a cluster must be stable in two ways:

| Stable in | Meaning | How it is checked on IS |
|---|---|---|
| **Space** | The good models form a real area of the matrix, and they are all similarly good: if 20/50 is good, 18/47 and 23/55 are too | k is chosen so that the clusters are real areas (prediction strength). Inside a cluster, the spread of net Sharpe across its models must be small |
| **Time** | The area is good all through IS, not in one lucky stretch | The IS chunk is cut into 4 time blocks. The cluster's average net Sharpe must be above 0 in every block, and the spread across the blocks must be small |

Time is then checked a second time across chunks: the OOS filter drops a set whose Sharpe decays from IS to OOS.

Split the data of one timeframe into chunks of **10,000 candles**. Each round uses three chunks in a row:

```
chunk:    1      2      3      4      5
round 1: [ IS ][ OOS ][LIVE]
round 2:        [ IS ][ OOS ][LIVE]
round 3:               [ IS ][ OOS ][LIVE]
result:                [ L3 ][ L4 ][ L5 ]   joined into one equity curve
```

1. **IS (in-sample):** find the most stable cluster of the matrix, in space and in time, with **k-means clustering**. Take **5 models** from it, not one, and weight them by how correlated they are on IS. These models with their weights are the round's **set**.
2. **OOS (out-of-sample):** a filter. The set must still make money on data it was not chosen from, **and its Sharpe must not decay** too much from IS.
3. **Live:** trade the set that passed, with nothing changed. **Only live results count.**
4. Move forward one chunk and repeat. Each round is independent: it doesn't use anything chosen in an earlier round.

This is how my mentor works (22 Dec): after the backtest, don't take the parameters with the best metric. Find the clusters with k-means, take the most stable area and run 5-10 parameter sets from it, weighted by the correlations of the strategies in the cluster. In OOS, a profit is not enough. If IS has Sharpe 3 and OOS falls to Sharpe 1, it still makes money, but the alpha is decaying, so it is dropped.

The final result is the live chunks joined into one equity curve, against Buy & Hold on the same dates.

One rule stays: **a chunk is never traded with parameters chosen or filtered on that same chunk.** That would be lookahead. The OOS chunk is used for the decision, so it is no longer clean. That is why the result comes only from the third chunk.

The real counts and dates, printed in Step 17 (23 Dec). Live from = start of chunk 3:

| Timeframe | Candles | One chunk | Chunks | Unused at start | Rounds = live chunks | Live from |
|---|---|---|---|---|---|---|
| `15m` | 225,120 | ~104 days | 22 | 5,120 | 20 | 2019-04-19 16:00 |
| `30m` | 112,560 | ~208 days | 11 | 2,560 | 9 | 2019-11-14 00:00 |
| `1h` | 56,280 | ~417 days | 5 | 6,280 | 3 | 2021-07-31 00:00 |
| `4h` | 14,070 | ~4.6 years | 1 | | 0 | not possible |
| `1d` | 2,345 | ~27 years | 0 | | 0 | not possible |

Chunk edges line up (a `30m` chunk is two `15m` chunks, a `1h` chunk four), but each timeframe has a different number of rounds, so each runs its own walk-forward.

### Rules, fixed before the first run

These are my defaults. The ones marked * wait for my mentor's answer (section 7), but the work goes ahead with the default.

| Decision | Rule | Why |
|---|---|---|
| Period | 2018-08-01 to 2024-12-31, the same as Case 1 train + test | Same warm-up as Case 1. Signals are still computed on the full history from 2018-01-01 |
| Where chunks start | Count back from the last candle of 2024. The leftover candles at the start are not used | The last live chunk ends on the last date |
| Timeframes * | `15m`, `30m`, `1h`. Leave out `4h` and `1d` | Fewer than 30,000 candles, so not even one round |
| Matrices | The same as Case 1 (`sweep` block). Case 1's window is not used: k-means finds the cluster | Only the period changes, so the two cases can be compared |
| `min_round_trips` per chunk * | `15m`: 3, `30m`: 3, `1h`: 4 | Case 1's 15 scaled to a chunk (15 × chunk days / 1,614 train days = 1, 2, 4), with a floor of 3 so a Sharpe never rests on one or two trades |
| Models k-means sees | Every model of the IS chunk with enough round trips (rare models dropped). No top-share filter. *Changed 25 Dec after my mentor's answer: was the top 10% by IS net Sharpe (Step 19b)* | My mentor's method. A top 10% cut chooses by best metric before clustering, and its edge is arbitrary: a lucky model among poor neighbours passes it, and an area just below the cut is never seen. k-means should see all the models and separate good areas from bad ones itself |
| Where k-means puts them | Each parameter scaled to 0-1 by its range in the `sweep` block (`fast`: (fast − 2) / 98), **plus net Sharpe scaled to 0-1 by the chunk's worst and best model** (worst 0, best 1). k-means on these columns with the k of the next row. `n_init=10`, `random_state=0`. *Changed 25 Dec: net Sharpe was not a feature (Step 19b)* | Clusters are areas of the matrix where the Sharpe is also similar: two models with close parameters but very different Sharpes are kept apart. Without scaling, `slow` (range 197) spreads twice as far as `fast` (range 98), so k-means would cut the matrix mostly along `slow`. Sharpe has no fixed range, so it is scaled by the chunk. k-means starts from random centres, so a fixed seed gives the same clusters every run |
| How many clusters (k) * | Chosen again each round, on IS only, by **prediction strength**. Split the models at random into halves X and Y. Cluster each half with k. Group Y's models by X's centres, and check whether models that are together in Y's own clusters are also together under X's centres. Prediction strength = that share, for Y's worst cluster, averaged over 5 random splits. Try k = 2, 3, ... 12; the **largest k with prediction strength ≥ 0.8** wins | Stable in space: if an area is real, clustering half of the models finds it too. Too large a k cuts a real area in two, at a different place in each half, so the halves disagree. The largest k that still agrees gives the most detail that is still real. k = 1 always agrees, so it is not tried. 0.8 is the rule of thumb of Tibshirani & Walther (2005). Fixed seed, so the same k every run |
| No k reaches 0.8 | No set: stay in cash for that live chunk | The good models are scattered, not in areas: no stable cluster, no trade |
| Stable in time * | Cut the IS chunk into **4 blocks** of equal length (about 26 days each on `15m`). For each model, net Sharpe in each block, from the same chunk run. A model with no position in a block counts as 0 there. The cluster's block Sharpe = the average over its models | Stable in time: a cluster that made all its money in one block was lucky in that stretch. Averaging over the cluster's models (at least 25) makes a block's number much less noisy than one model's |
| The stable cluster * | A cluster can be chosen only if it has at least 25 models **and** its block Sharpe is above 0 in all 4 blocks. Score each one left: **average − std across its models − std across the 4 blocks**, all of net Sharpe. The highest score wins | Stability first: a cluster that is too small or loses money in any block is out, however high its Sharpe. Then the same "average − std" idea as Case 1, now with one std for space and one for time |
| No stable cluster | No set: stay in cash for that live chunk | Like rule 3 of Case 1: no stable area, no trade |
| Models in the set * | 5 models spread over the cluster: k-means again inside the chosen cluster with k = 5, and the model nearest each centre | My mentor takes 5-10. 5 is the low end. Spread over the area, so they are not 5 copies of one model and the correlation weights have something to do. Not the 5 best Sharpes: that would be choosing by best metric again |
| Weights * | Correlation of the 5 models' IS daily net returns. `weight ∝ 1 / average correlation with the other 4` (floor 0.1), then scaled to sum to 1. Used only after the cluster is chosen | My mentor weights by the correlations of the strategies in the cluster; the exact formula is mine. A model that moves less like the others adds more diversification, so it gets more weight. The floor stops one weight from exploding |
| How a set trades | Each model trades its own share of the money (its weight) from the start of the chunk, with no rebalancing. Set equity = Σ weight × model equity | Like 5 separate accounts: no hidden rebalancing costs |
| OOS filter * | Pass if the set's OOS net Sharpe is > 0 **and** at least 0.5 × its IS net Sharpe. IS net Sharpe ≤ 0, or no trades in OOS (Sharpe NaN), fails | My mentor's decay check. 0.5 is my threshold: IS 3 → OOS 1 fails, IS 2 → OOS 1.2 passes |
| Set fails the filter * | Stay in cash for that live chunk | Swapping models in after seeing OOS would turn OOS into a second choice |
| Each chunk run | Engine on the chunk alone, starting flat | IS, OOS and live are measured the same way, and rounds stay independent |
| End of a chunk, for a set | If a model's position is 1 on the last bar, charge it one exit cost there. Done the same way on IS, OOS and live | The next chunk starts flat, so the position is sold. Without this, about 20 exits on `15m` would be free. The same on IS and OOS so the decay check compares like with like |
| Reporting | All 6 walk-forwards, and also each one cut to 2023-2024 | Choosing the best walk-forward afterwards is a choice made on live data. Case 1 can only be compared on the same dates |

By now the 2023-2024 result of Case 1 is known, so commit these rules before the first Case 2 run and don't adjust them afterwards.

### Step 16: Write the rules down
- [ ] Send my mentor the questions in section 7 (the * rules above)
- [x] Add a `rolling` block to `setting.yaml`:

  ```yaml
  rolling:                      # Case 2: walk-forward, chunks counted back from the last candle
    period: ["2018-08-01", "2024-12-31"]
    chunk_size: 10000           # candles per chunk
    data_frequency: [15m, 30m, 1h]
    min_round_trips: {15m: 3, 30m: 3, 1h: 4}
    k_range: [2, 12]            # k-means tries k = 2, 3, ... 12 each round
    ps_threshold: 0.8           # the largest k with prediction strength >= this wins, else cash
    ps_splits: 5                # random half-splits averaged in the prediction strength
    n_blocks: 4                 # IS chunk cut into 4 time blocks, for stability in time
    min_cluster_size: 25        # smaller clusters can't be chosen
    n_models: 5                 # models in each round's set, spread over the chosen cluster
    min_avg_corr: 0.1           # floor on the average correlation in the weights
    oos_min_sharpe: 0           # pass if the set's OOS net Sharpe > this
    oos_min_ratio: 0.5          #   and >= this x its IS net Sharpe (decay check), else cash
    compare: ["2023-01-01", "2024-12-31"]   # also report the live result on these dates only
  ```

  The matrices (`fast`, `slow`, `period`, ...) are read from the `sweep` block, so they are not repeated here. Their first and last values also scale the parameters for k-means.
- [x] Test: the `rolling` block loads, every timeframe in `data_frequency` has a `min_round_trips`, `n_models` is between 5 and 10, `min_cluster_size` is at least `n_models`, `k_range` starts at 2 or more, `ps_threshold` is between 0 and 1, and `n_blocks` is at least 2
- [x] **Commit** before any Case 2 run. The commit time proves the rules came first

### Step 17: Chunks and rounds (`rolling.py`)
- [x] `make_chunks(index, size)`: the (first time, last time) of each full chunk, oldest first, counted back from the last bar:

  ```python
  def make_chunks(index, size):
      n = len(index) // size                           # full chunks only
      first = len(index) - n * size                    # leftover candles at the start, unused
      return [(index[first + k * size], index[first + (k + 1) * size - 1]) for k in range(n)]
  ```

  `index` is the price index already cut to `rolling.period`. Chunks count rows, not days, so a filled gap still counts as one candle.
- [x] `make_rounds(n_chunks)`: one dict per round, with chunk numbers counted from 1:

  ```python
  def make_rounds(n_chunks):
      return [{"round": k, "is": k, "oos": k + 1, "live": k + 2} for k in range(1, n_chunks - 1)]
  ```

- [x] Test with a hand example: 25 bars and `size` 10 give 2 chunks, bars 5-14 and 15-24, bars 0-4 unused, and 0 rounds. 35 bars give 3 chunks and 1 round
- [x] Test: every chunk has exactly `size` bars, chunks don't overlap, and the last chunk ends on the last bar
- [x] Print the chunks of `15m`, `30m` and `1h` and replace the estimates in the table above with the real dates and counts

### Step 18: Every model on every chunk (`rolling.py`, `stages/rolling_sweep.py`)

One search per timeframe, not one per round. Each model's signal is computed once on the full history, then the engine runs on each chunk on its own. The rounds then choose from this table, and rerun only the 5 models of each set (Step 19 needs their bar-by-bar returns for the correlations).

- [x] `run_model_chunks(strategy, prices, chunks, cost_rate, n_blocks)`, one row per chunk. It is `run_model` from Case 1 with a loop over chunks, plus the net Sharpe of each time block of the chunk (`sharpe_net_b1` ... `sharpe_net_b4`) for stability in time:

  ```python
  def run_model_chunks(strategy, prices, chunks, cost_rate, n_blocks):
      signal = strategy.generate_signals(prices)                   # full history, once
      rows = []
      for chunk, (start, end) in enumerate(chunks, start=1):
          result = run_backtest(prices.loc[start:end], signal.loc[start:end], cost_rate)
          row = {**vars(strategy), "chunk": chunk, **summarize(result)}
          daily = daily_returns(result["equity_net"])
          for b, days in enumerate(np.array_split(np.arange(len(daily)), n_blocks), start=1):
              row[f"sharpe_net_b{b}"] = sharpe(daily.iloc[days])  # block b of the same run, NaN if flat
          rows.append(row)
      return rows
  ```

  `np.array_split` cuts the day numbers 0, 1, 2, ... into `n_blocks` runs in time order, as equal as possible. The blocks are slices of one run of the chunk, not separate runs, so a position held across a block edge is not sold there.

- [x] Run it on many cores with Step 14's functions, so one function serves both strategies:

  ```python
  job = partial(run_model_chunks, prices=prices, chunks=chunks, cost_rate=cost_rate, n_blocks=n_blocks)
  results = run_parallel(job, make_sma_models(fasts, slows), n_jobs)     # one list of rows per model
  table = pd.DataFrame([row for rows in results for row in rows])         # flatten into one table
  ```

- [x] If a model is already long when a chunk starts, the chunk buys at its second bar and pays the cost. That is what starting the model fresh on that chunk would do. Write this in the docstring
- [x] Test: the row of chunk 2 equals `run_backtest` on chunk 2 alone (SMA 20/50 on made-up prices)
- [x] Test: with `n_blocks` 4, each row has `sharpe_net_b1` to `sharpe_net_b4`; on made-up prices that rise only in the first quarter of the chunk, a model that is long all chunk has a positive `sharpe_net_b1` and NaN (flat price, no risk) in the other blocks
- [x] Test: changing a price in the last chunk doesn't change the rows of earlier chunks
- [x] Stage `rolling_sweep`: for each timeframe in `rolling.data_frequency` and each strategy, save `reports/rolling/sweeps/<sma|rsi>_<tf>.csv` as soon as it finishes. In `main.py`, not in `all`. Add `save_rolling_csv` to `save.py`, written like the `save_sweep` that Step 15 deletes
- [x] Trial run on a small matrix: `fast` 19-21, `slow` 49-51, `1h`, with `n_jobs` 1 and 18: the two tables must be equal
- [x] Time 200 models on `15m` before the full run. On one core it would take about 1.5 times the Case 1 search for the same three timeframes (2,345 days against 1,614): around 1 hour for SMA and 2 hours for RSI, plus the extra engine calls (22 per model on `15m`). Divide by the speed-up measured in Step 14
  | Table | 200 models (n_jobs 18) | Estimate for the full matrix |
  |---|---|---|
  | SMA `15m` | 15s | 15s × 14,751 / 200 ≈ 18 min |
  | RSI `15m` | 31s | 31s × 27,869 / 200 ≈ 72 min |
  | `30m` (half the bars of `15m`) | | (18 + 72) / 2 ≈ 45 min |
  | `1h` (a quarter) | | (18 + 72) / 4 ≈ 23 min |
  | All 6 tables | | ≈ 2.5 hours |
- [x] Full run. Table sizes: SMA `15m` 14,751 × 22 = 324,522 rows, RSI `15m` 27,869 × 22 = 613,118 rows

### Step 19: Choose a set on IS, check for decay on OOS (`choose.py`, `after_choose.py`, `run.py`, `stages/rolling_choose.py`)

> Changed in Step 19b (25 Dec): k-means no longer sees the top 10% on parameters only, but every model with enough round trips, on parameters and net Sharpe. The code below is the first version, kept as a record.

The rules are in the table above (k-means, k by prediction strength, stable in time, the stable cluster, models in the set, weights, how a set trades, OOS filter). Each piece is a small function, so each can be tested on a hand example. The k-means functions go in `choose.py` (tests in `test_choose.py`). `close_out`, `run_chosen_models`, `set_weights`, `combine` and `passes_oos` trade the chosen set, so they go in `after_choose.py` (tests in `test_after_choose.py`). `run_round` puts one round together in its own file `run.py` (tests in `test_run.py`), so `rolling.py` stays about chunks and doesn't load scikit-learn.

- [x] Add `scikit-learn>=1.5` to `requirements.txt` and install it. It has `KMeans`
- [x] `score.py`: `cluster_scores` and `score_models` (Case 1's window) are no longer used by Case 2. Search for their names, then delete them, their tests in `test_score.py` and `window` in the `sweep` block. Case 1 keeps them on `main`. Then rename `score.py` to `choose.py` and `test_score.py` to `test_choose.py`: the file now chooses the cluster and the set
- [x] `scale_params(rows, ranges)`: `ranges` is the strategy's block in `sweep`, for example `{"fast": [2, 100, 1], "slow": [3, 200, 1]}`:

  ```python
  def scale_params(rows, ranges):
      """Each parameter to 0-1 by its range in the sweep block, so they all count the same"""
      return np.column_stack([(rows[p] - first) / (last - first) for p, (first, last, _) in ranges.items()])
  ```

- [x] `prediction_strength(points, k, n_splits, seed)`: how well two random halves of the models agree on k clusters, from 0 to 1:

  ```python
  def prediction_strength(points, k, n_splits, seed=0):
      rng = np.random.default_rng(seed)
      scores = []
      for _ in range(n_splits):
          order = rng.permutation(len(points))
          x, y = points[order[: len(points) // 2]], points[order[len(points) // 2 :]]
          by_x = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x).predict(y)   # Y grouped by X's centres
          by_y = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(y)      # Y grouped by itself
          shares = []
          for j in range(k):
              labels = by_x[by_y == j]                  # X's labels of the models in Y's cluster j
              n = len(labels)
              if n < 2:
                  continue                              # no pairs in a cluster of one
              counts = np.bincount(labels)
              shares.append((counts * (counts - 1)).sum() / (n * (n - 1)))   # pairs still together
          scores.append(min(shares, default=0.0))       # Y's worst cluster (0 if Y has only clusters of one)
      return np.mean(scores)
  ```

  In Y's cluster j, a pair of models is "still together" if X's centres also put both models in one group. If X's labels in cluster j are counted as `counts`, a label with c models gives c × (c − 1) / 2 such pairs, out of n × (n − 1) / 2 pairs in all (the halves cancel). The worst cluster counts, so one area cut in two is enough to fail k.
- [x] `choose_k(points, k_range, threshold, n_splits)`: the largest k whose prediction strength reaches the threshold, or `None`:

  ```python
  def choose_k(points, k_range, threshold, n_splits):
      first, last = k_range
      ks = [k for k in range(first, last + 1) if k <= len(points) // 2]   # each half needs k models
      passing = [k for k in ks if prediction_strength(points, k, n_splits) >= threshold]
      return max(passing) if passing else None
  ```

- [x] `choose_cluster(is_rows, ranges, min_round_trips, top_share, k_range, ps_threshold, ps_splits, min_cluster_size)`: the most stable cluster of the IS chunk, in space and in time. It returns the cluster's rows and a dict for the choices file, or `None` and the dict for cash:

  ```python
  from sklearn.cluster import KMeans

  rows = drop_rare_models(is_rows, min_round_trips).dropna(subset=["sharpe_net"])
  good = rows[rows["sharpe_net"] >= rows["sharpe_net"].quantile(1 - top_share)]   # top 10%
  points = scale_params(good, ranges)
  k = choose_k(points, k_range, ps_threshold, ps_splits)
  if k is None:
      return None, {"k": None}                                     # no real areas: cash
  labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(points)
  blocks = good.filter(like="sharpe_net_b").fillna(0)             # flat in a block: earned 0 there
  block_mean = blocks.groupby(labels).mean()                      # one row per cluster, one column per block
  stats = pd.DataFrame({
      "size": good.groupby(labels).size(),
      "mean": good.groupby(labels)["sharpe_net"].mean(),
      "std_space": good.groupby(labels)["sharpe_net"].std(),      # uneven across the cluster's models
      "std_time": block_mean.std(axis=1),                         # uneven across the IS blocks
      "worst_block": block_mean.min(axis=1),
  })
  stats = stats[(stats["size"] >= min_cluster_size) & (stats["worst_block"] > 0)]   # stability first
  if stats.empty:
      return None, {"k": k}                                        # no stable cluster: cash
  stats["score"] = stats["mean"] - stats["std_space"] - stats["std_time"]
  best = stats["score"].idxmax()
  return good[labels == best], {"k": k, **stats.loc[best].to_dict()}
  ```

  `n_init=10` runs k-means 10 times from different starts and keeps the best split, so one unlucky start doesn't decide the cluster.
- [x] `pick_set(cluster, ranges, n_models)`: 5 models spread over the chosen cluster:

  ```python
  from sklearn.metrics import pairwise_distances_argmin

  points = scale_params(cluster, ranges)
  centres = KMeans(n_clusters=n_models, n_init=10, random_state=0).fit(points).cluster_centers_
  nearest = pairwise_distances_argmin(centres, points)            # for each centre, the row of the nearest model
  return cluster.iloc[np.unique(nearest)]                         # two centres can share one model (rare): keep it once
  ```

- [x] `close_out(result, cost_rate)`: if the last position is 1, subtract `cost_rate` from the last bar's `net` and recompute `equity_net`
- [x] `run_chosen_models(strategies, prices, start, end, cost_rate)`: each model's signal on the full history, `run_backtest` on the chunk alone, then `close_out`. One result per model
- [x] `set_weights(corr, min_avg_corr)`: `corr` is the correlation matrix of the models' IS daily net returns (`daily_returns` from `metrics.py`, joined with `pd.concat(axis=1)`, then `.corr()`):

  ```python
  n = len(corr)
  avg = (corr.sum() - 1) / (n - 1)                 # each row's sum includes 1 for the model itself
  raw = 1 / avg.clip(lower=min_avg_corr)
  return raw / raw.sum()
  ```

- [x] `combine(results, weights)`: one result for the set. Each model trades its weight of the money from the start of the chunk, with no rebalancing:

  ```python
  set_ = pd.DataFrame({col: sum(w * r[col] for w, r in zip(weights, results))
                       for col in ["equity_gross", "equity_net", "position"]})
  for kind in ["gross", "net"]:
      equity = set_[f"equity_{kind}"]
      set_[kind] = equity / equity.shift(1, fill_value=1) - 1      # the set's bar returns
  ```

  `summarize()` counts round trips from a 0/1 position, so for a set add up the models' round trips instead. `position` is now the share of money invested, so its mean is still `time_invested`.
- [x] `passes_oos(is_sharpe, oos_sharpe, min_sharpe, min_ratio)`, my mentor's decay check:

  ```python
  return is_sharpe > 0 and oos_sharpe > min_sharpe and oos_sharpe >= min_ratio * is_sharpe
  ```

  Any comparison with NaN is False, so no trades fails.
- [x] `run_round(...)` in `run.py`: `choose_cluster` and `pick_set` on the IS rows of the Step 18 table; `run_chosen_models` on IS, then `set_weights` from those results; `combine` on IS and on OOS with the **same** weights; `passes_oos`. It returns one row per round (the IS, OOS and live dates, the chosen k, the cluster's size, average, std across models, std across blocks, worst block and score, the set's IS and OOS net Sharpe, OOS / IS, `passed`) and one row per model of the set (parameters, IS net Sharpe, weight)

  Example on made-up rising prices (1,200 daily bars, chunks of 400, 48 SMA models, `top_share` 1, k 2, 3 models):

  ```text
  round_ = {"round": 1, "is": 1, "oos": 2, "live": 3}
    is   = chunks[0] = 2020-01-01 → 2021-02-03
    oos  = chunks[1] = 2021-02-04 → 2022-03-10
    live = chunks[2] = 2022-03-11 → 2023-04-14

  1. choose_cluster on the chunk-1 rows → k = 2, best cluster: 24 models, mean 3.32, std_space 0.29, std_time 1.73 → score 3.32 − 0.29 − 1.73 = 1.30
  2. pick_set → 3 models: (6,10), (6,13), (6,16)
  3. rerun them on IS → correlations of their daily returns → set_weights → 0.339, 0.328, 0.333
  4. combine on IS → set's IS Sharpe 3.29
     combine on OOS, same weights → set's OOS Sharpe 4.47
  5. passes_oos(3.29, 4.47, 0, 0.5): 3.29 > 0 ✔, 4.47 > 0 ✔, 4.47 ≥ 1.64 ✔ → passed = True
  ```

- [x] Tests with hand examples:
  - (done) `scale_params`: the first value of a range gives 0, the last 1, the middle 0.5
  - (done) `prediction_strength`: three tight blobs far apart, 30 points each, give 1.0 with k = 3. With k = 6 each blob is cut, so the result is clearly below 1
  - (done) `choose_k`: three tight blobs give 3, two give 2 (`k_range` [2, 6], threshold 0.8). With threshold 1.01 the result is `None`
  - (done) `choose_cluster`, stable in space: two blobs far apart on the grid, 6 × 6 = 36 models each and square after scaling (`slow` in steps of 2), `top_share` 1, `min_cluster_size` 25. A thin 6 × 5 rectangle failed: every half cut it the same way, so k = 4 passed prediction strength and each piece fell below 25. Blob A has net Sharpe alternating 0.95 and 1.05, and block Sharpes 0.9, 1.0, 1.1, 1.0 for every model. Blob B alternates 0.5 and 2.5, so it holds the best single model, with block Sharpes 1.5 in every block. A is chosen: score 1.0 − 0.0507 − 0.0816 ≈ 0.87 against 1.5 − 1.014 − 0 ≈ 0.49
  - (done) `choose_cluster`, stable in time (the gate): blob A against blob C, where every model has net Sharpe 3.0 and block Sharpes 3.2, 3.2, 3.2, −0.01. C's score would be 3.0 − 0 − 1.6 ≈ 1.4, higher than A's, but it loses money in block 4, so A is chosen
  - (done) `choose_cluster`, stable in time (the penalty): blob A against blob D, where every model has net Sharpe 1.2 and block Sharpes 0.2, 2.2, 0.2, 2.2. All blocks are positive, but D's score is 1.2 − 0 − 1.15 ≈ 0.05, so A is chosen. Without the time std, D would win (1.2 against 0.95)
  - (done) `choose_cluster`: with `min_cluster_size` 37 the result is `None`; with a NaN block Sharpe for every model of A (flat in that block), A's worst block is 0 and A can't be chosen
  - (done) `pick_set`: on blob A, 5 different models, all from the blob, and spread out: together they cover at least half of the blob's range in each parameter
  - (done) `set_weights`: correlations A-B 0.9, A-C 0.5, B-C 0.5 give averages 0.7, 0.7, 0.5 and weights 0.294, 0.294, 0.412
  - (done) `combine`: two models at 0.5 each, one flat, one +10%: the set ends at +5%
  - (done) `close_out`: a chunk that ends long pays one exit cost on the last bar; one that ends flat pays nothing
  - (done) `passes_oos`: IS 3 → OOS 1 fails, IS 2 → OOS 1.2 passes, IS -1 → OOS 0.5 fails, OOS NaN fails
  - (done) `run_round` (`test_run.py`): on the rising prices of the example above, k = 2, 3 models, weights add up to 1, the dates come from chunks 1, 2, 3, and the set passes
- [x] Test (no lookahead): changing prices in the live chunk changes nothing; changing the OOS chunk can change `passed`, but never the set or its weights
- [x] Stage `rolling_choose`: for each walk-forward, save `reports/rolling/choices_<sma|rsi>_<tf>.csv` (one row per round) and `sets_<sma|rsi>_<tf>.csv` (one row per model per round)
- [x] Charts (`plotting/rolling.py`):
  - The set's parameters against round, for example `fast` and `slow` for SMA, with the chosen cluster's centre larger than the 5 models. This shows whether the cluster moves, which is my mentor's claim
  - For the first and last round of each walk-forward: the top 10% of models as dots coloured by k-means cluster, the chosen cluster outlined and the 5 models marked. SMA: `fast` against `slow`; RSI: `buy_below` against `sell_above`, one panel per few `period` values. This shows whether the clusters are real areas (stable in space)
  - Prediction strength against k for the same rounds, with the 0.8 line and the chosen k marked; and the chosen k against round
  - The chosen cluster's 4 block Sharpes against round, as a small grid. This shows whether it is stable in time inside IS
  - IS and OOS net Sharpe of the set against round, with the rounds that failed marked. This shows the decay
- [x] **Commit** the choices before the live run, for the same reason as Step 11. These are the choices from the full tables of Step 18's full run, not the trial ones committed with "Finish Step 19"

### Step 19b: Cluster on parameters and Sharpe (`choose.py`, my mentor's correction, 25 Dec)

My mentor's answer: on IS, k-means clusters the models **on their Sharpe**. Step 19 did it the other way: it kept the top 10% by net Sharpe first, then clustered those models on their parameters only, so k-means never saw a Sharpe. Now k-means sees every model with enough round trips, and each model's point is its parameters **and** its net Sharpe, all scaled to 0-1. The rest of Step 19 does not change: k by prediction strength, the block gate and the score, `pick_set` (still spread over the parameters only), the weights and the OOS filter.

Example (`fast` range 2-100, `slow` range 3-200; the chunk's worst net Sharpe −0.5, best 1.5, so Sharpe is scaled by (s + 0.5) / 2):

| Model | `fast` scaled | `slow` scaled | Net Sharpe → scaled | Point |
|---|---|---|---|---|
| 90/150 | 0.90 | 0.75 | −0.5 → 0.00 | [0.90, 0.75, 0.00] |
| 92/155 | 0.92 | 0.77 | 1.5 → 1.00 | [0.92, 0.77, 1.00] |

On parameters only the two models are 0.03 apart, the same area. With Sharpe they are √(0.02² + 0.02² + 1²) = 1.00 apart, so k-means can keep the losing model out of the winner's cluster.

- [ ] `usable_models(slice_table, min_round_trips)` replaces `top_models`: the same first line, without the quantile cut:

  ```python
  def usable_models(slice_table, min_round_trips):
      return drop_rare_models(slice_table, min_round_trips).dropna(subset=["sharpe_net"])
  ```

- [ ] `cluster_points(table, ranges)`: the k-means points, parameters then net Sharpe:

  ```python
  def cluster_points(table, ranges):
      sharpe = table["sharpe_net"]
      scaled_sharpe = (sharpe - sharpe.min()) / (sharpe.max() - sharpe.min())   # worst 0, best 1
      return np.column_stack([scale_params(table, ranges), scaled_sharpe])
  ```

- [ ] `choose_cluster(is_rows, ranges, min_round_trips, k_range, ps_threshold, ps_splits, min_cluster_size)`: no `top_share`. It starts with `usable_models` and `cluster_points`; everything after `choose_k` is unchanged. Rename `good` to `models`: they are no longer only the good ones
- [ ] Remove `top_share` from `setting.yaml`, `run.py`, `test_run.py` and `test_choose.py`
- [ ] `stages/rolling_plot.py`, `recluster`: the same two calls as `choose_cluster`, or its k check fails. The cluster chart now shows every usable model, not the top 10%: change its title
- [ ] Test `cluster_points`: rows with `fast` 2, 51, 100, `slow` 10, 15, 20 (range 10-20) and net Sharpe −0.5, 0.5, 1.5 give 3 columns, and the last one is 0, 0.5, 1
- [ ] Rerun `test_choose.py`. The `choose_cluster` blob tests were built for points without Sharpe; if the Sharpe column splits a blob (blob B alternates 0.5 and 2.5), fix the test data and write down why
- [ ] Rerun `rolling_choose` and `rolling_plot`. k-means now sees all ~14,751 SMA models per `15m` round instead of ~1,475, so time one round first. Compare with the Step 19 choices: k, cash rounds, where the clusters sit
- [ ] Ask my mentor whether Sharpe should count more: it is 1 of 3 columns for SMA but only 1 of 4 for RSI
- [ ] **Commit** the new choices before the live run of Step 20, for the same reason as Step 11

### Step 20: Trade the live chunks and join them (`live.py`, `compare.py`, `stages/rolling_live.py`)

Step 19 saved each round's set, its weights and `passed`. This step trades each set on its live chunk, joins the live chunks of a walk-forward into one result, and measures it against Buy & Hold on the same dates. Nothing is chosen here: every decision is read from Step 19's files.

New logic goes into new files, one job each. Existing files change in two places only: `save.py` gets two small read/write functions, because every file in `reports/` is read and written there, and `main.py` gets the stage. `after_choose.py`, `rolling.py` and `run.py` are used as they are.

| File | Functions | Job |
|---|---|---|
| `src/live.py` (new) | `cash`, `trade_set`, `live_round`, `restart_equity`, `join_live` | Trade each round's live chunk, then join the chunks |
| `src/compare.py` (new) | `buy_and_hold`, `cut_dates`, `summarize_set`, `compare_rows` | The joined result and Buy & Hold, on the whole live span and on 2023-2024 |
| `src/save.py` | adds `save_equity`, `load_equity` | Daily equity of the live results |
| `src/stages/rolling_live.py` (new) | `run(cfg)` | Calls them for each walk-forward and saves the files |
| `tests/test_live.py`, `tests/test_compare.py` (new) | | Tests for every function, on made-up prices |

**`live.py`: trade each round's live chunk, then join**

- [ ] `cash(index)`: stay in cash on these bars. `position`, `turnover`, `entries`, `gross` and `net` are 0, and both equities stay at 1. A traded chunk has the same columns, so the two can be joined. Test: every bar has return 0 and equity 1
- [ ] `trade_set(set_rows, model_class, params, prices, start, end, cost_rate)`: one round's set on one chunk alone, with its weights from IS. It returns the set's result and each model's result:

  ```python
  models = [model_class(**{p: int(row[p]) for p in params}) for _, row in set_rows.iterrows()]
  results = run_chosen_models(models, prices, start, end, cost_rate)      # rerun + close out, as on IS and OOS
  set_ = combine(results, set_rows["weight"])
  set_["entries"] = sum(((r["turnover"] == 1) & (r["position"] == 1)).astype(int) for r in results)
  return set_, results
  ```

  `entries` counts the models that buy on each bar. `summarize()` can't count a set's round trips: it looks for bars where the turnover is 1, but a set's turnover is a share of the money. In the example below it finds 1 round trip (the one bar where all three models bought together) instead of 40. Test: on chunk 2 of the made-up prices of `test_after_choose.py`, the result equals `combine(run_chosen_models(...), weights)` done by hand, and `entries` adds up to the models' own round trips
- [ ] `live_round(choices, sets, round_, chunks, prices, model_class, params, cost_rate)`: the live chunk of one round. Like `run_round`, it takes one round of Step 19's files. It returns the part to join and one row for `live_<walk>.csv` (`round`, `live_start`, `live_end`, `passed`, `set_live_sharpe`, `best_live_sharpe`, `round_trips`):

  | The round in Step 19's files | Part to join | Row |
  |---|---|---|
  | A set that passed OOS | The set's result | The set's live net Sharpe and round trips, and its best IS model alone |
  | A set that failed OOS | `cash` | The same. The set is traded for Step 21's analysis only, never joined |
  | No set (no k, or no stable cluster) | `cash` | NaN, 0 round trips |

  The best IS model alone is the set's model with the highest IS net Sharpe, run on the live chunk alone: what choosing by the best metric would have earned. It is for the analysis only. An all-cash walk-forward has an empty sets file (`load_rolling_rows` returns an empty table), so check `sets.empty` before filtering by round.

  Test on the example of Step 19 (1,200 made-up rising daily bars; set (6,10), (6,13), (6,16) with weights 0.339, 0.328, 0.333; passed):

  ```text
  live = chunks[2] = 2022-03-11 → 2023-04-14 (400 bars)
  trade_set → 40 round trips, live net Sharpe 4.61, cum. net +138%
  best IS model alone: (6,16), IS 3.52 → live 4.63
  passed → part = the set's result
  ```

  With `passed` set to False, the part is cash (equity 1 at the end) and the row still shows 4.61. With an empty sets table, the part is cash and the row has NaN. In all three cases the part covers exactly the bars of the live chunk
- [ ] `restart_equity(result)` and `join_live(parts)`:

  ```python
  def restart_equity(result):
      """Equity again from the bar returns, starting at 1: after joining chunks or cutting dates"""
      result = result.copy()
      for kind in ["gross", "net"]:
          result[f"equity_{kind}"] = (1 + result[kind]).cumprod()
      return result

  def join_live(parts):
      return restart_equity(pd.concat(parts))          # the live chunks in order, one equity curve
  ```

  Each part starts at equity 1, so the joined equity ends at the product of the parts' ends. Test by hand: a +10% chunk, a cash chunk, then a +10% chunk give equity 1.1, flat at 1.1, then 1.21 = 1.1 × 1.1

**`compare.py`: the live result against Buy & Hold on the same dates**

- [ ] `buy_and_hold(prices, start, end, cost_rate)`: one Buy & Hold run over the whole live span (first live bar to the last bar of 2024), with the signal on the full history like every run, and the same costs
- [ ] `cut_dates(result, start, end)`: `restart_equity(result.loc[start:end])`. A position carried into the cut is not a new trade, so Buy & Hold shows 0 round trips on 2023-2024. Test: equity 1, 1.1, 1.21, 1.331 (three bars of +10%) cut from the third bar gives 1.1, 1.21
- [ ] `summarize_set(result)`: `summarize(result)`, with `round_trips` replaced by `result["entries"].sum()` and `buys_sells` dropped (a set's turnover is a share of the money, not a number of trades). Test: two models at 0.5 that each buy once give 2 round trips; `summarize()` alone gives 0, because the set's turnover is 0.5, never 1
- [ ] `compare_rows(walk, live, benchmark, spans)`: for each span, one row for the set and one for Buy & Hold, both cut to the same dates:

  ```python
  rows = []
  for span, (start, end) in spans.items():
      rows.append({"walk": walk, "span": span, "run": "set", **summarize_set(cut_dates(live, start, end))})
      rows.append({"walk": walk, "span": span, "run": "buy_and_hold", **summarize(cut_dates(benchmark, start, end))})
  return rows
  ```

  `spans` is `{"live": (first live bar, last bar), "compare": rolling["compare"]}`, so 4 rows per walk-forward. Test on the live chunk of the example above: 4 rows. On the whole chunk the set has net Sharpe 4.61 against Buy & Hold's 5.30 (the made-up prices rise, so time out of the market costs return). Buy & Hold's row equals `summarize(buy_and_hold(...))`, and on a later span it has 0 round trips

**`save.py`: daily equity of the live results**

- [ ] `save_equity(result, name)`: `equity_gross` and `equity_net` at the last bar of each day (what Sharpe and drawdown use), to `reports/rolling/equity/<name>.csv`. On `15m` that is about 2,000 rows instead of 200,000 bars. `load_equity(name)` reads it back with the dates as a UTC index, like `load_result`

**Stage `rolling_live`**

- [ ] `stages/rolling_live.py`, `run(cfg)`, for each timeframe in `rolling.data_frequency`:
  1. Prices, chunks and rounds, as in `rolling_choose`. The live span runs from the first bar of round 1's live chunk to the last bar
  2. `buy_and_hold` on the live span, saved with `save_equity` as `buy_and_hold_<tf>`
  3. For SMA and RSI: read `choices_<walk>` and `sets_<walk>`, and stop with an error if the choices don't have one row per round (rerun `rolling_choose`). Call `live_round` for each round, then `join_live`. Save `live_<walk>.csv` (`save_rolling_rows`) and `equity/<walk>.csv` (`save_equity`). Print the number of bars (rounds × 10,000), the rounds traded and the live net Sharpe
  4. Add the walk-forward's `compare_rows`. After the last timeframe, save all of them as `reports/rolling/live_summary.csv`

  `model_class` is `STRATEGIES[name]` from `strategies.py`, and `params` is `list(cfg["sweep"][name])`. Add the stage to `main.py`, not to `all`

**Run**

- [ ] Trial run on the trial tables of Steps 18-19 (`15m`, 200 models each): `python main.py rolling_live --set "rolling.data_frequency=[15m]"`. It only checks that the stage runs and the files look right. Its numbers are not the result, and no rule changes after seeing them
- [ ] Before the real run: Step 18's full run (about 2.5 hours, so start it while you write this step's code), then `rolling_choose` and `rolling_plot` on the full tables with Step 19b's clustering, then Step 19b's **commit** of the choices
- [ ] Real run, **once**, on all 6 walk-forwards, like the test run of Case 1 in Step 12
- [ ] Check: Buy & Hold on 2023-2024 is close to Case 1's net Sharpe of 2.02. It is the same market; only the timeframe and one entry cost differ
- [ ] Write the live result in the log, then **commit** it with the files in `reports/rolling/`

### Step 21: Live charts, results and analysis (`plotting/live.py`, `stages/rolling_live_plot.py`)

The charts read the files of `rolling_live`, so they can be redrawn without trading again. The analysis only reads files: nothing in it changes a rule.

| File | Functions | Job |
|---|---|---|
| `src/plotting/live.py` (new) | `mark_rounds`, `add_live_sharpe` | Draw the rounds on the live charts |
| `src/stages/rolling_live_plot.py` (new) | `run(cfg)` | Two charts per walk-forward, in `reports/rolling/figures/` |

`plot_equity` and `plot_drawdown` (`plotting/equity.py`) and `plot_decay` (`plotting/rolling.py`) are used as they are: the daily equity files have the columns they need.

- [ ] `mark_rounds(ax, rounds)`: a dashed line at the start of each live chunk, and the cash chunks (`passed` False) shaded grey. `rounds` is `live_<walk>.csv`. A CSV gives its dates as text, so turn them into timestamps with `pd.to_datetime` first
- [ ] `add_live_sharpe(ax, rounds)`: drawn on top of `plot_decay`'s IS and OOS lines, the set's live net Sharpe in each round: filled = traded, hollow = failed OOS (traded for this chart only). The best IS model alone gets a small mark
- [ ] Stage `rolling_live_plot`, for each walk-forward:
  - `live_<walk>.png`: live equity against Buy & Hold with the drawdown below (`plot_equity`, `plot_drawdown`), then `mark_rounds` on both panels
  - `live_decay_<walk>.png`: `plot_decay(ax, choices)`, then `add_live_sharpe(ax, rounds)`. Skip it for an all-cash walk-forward, as `rolling_plot` does

  Add the stage to `main.py`, not to `all`
- [ ] Fill in this table, one row per walk-forward. Live from, Rounds and Rounds traded come from `live_<walk>.csv` (the first `live_start`, the number of rows, the rows with `passed`). The rest comes from `live_summary.csv`: run `set` or `buy_and_hold`, span `live`, and span `compare` for 2023-2024

| Strategy | Timeframe | Live from | Rounds | Rounds traded | Net Sharpe, live | Buy & Hold, same dates | Net Sharpe, 2023-2024 | Cum. return, net | Max DD, net | Round trips |
|---|---|---|---|---|---|---|---|---|---|---|
| SMA | `15m` | | | | | | | | | |
| SMA | `30m` | | | | | | | | | |
| SMA | `1h` | | | | | | | | | |
| RSI | `15m` | | | | | | | | | |
| RSI | `30m` | | | | | | | | | |
| RSI | `1h` | | | | | | | | | |

Case 1 on 2023-2024, for comparison: SMA chosen 1.70, RSI chosen 1.81, Buy & Hold 2.02 (net Sharpe).

- [ ] Write the table in the log
- [ ] The analysis answers these questions. Where to look is in brackets:
  - Does rolling beat Buy & Hold on the same dates? Does it beat Case 1 on 2023-2024? (the table, `live_<walk>.png`)
  - Does the chosen cluster move from round to round, or jump around at random? (`set_params_<walk>.png`)
  - Are the k-means clusters real areas of the matrix? Does the k from prediction strength still cut one area in two or join two areas into one? How often does no k reach 0.8? (`clusters_<walk>_round<r>.png`, `strength_<walk>.png`. Analysis only: the rule is not changed afterwards)
  - Is the chosen cluster's stability in time on IS a sign of stability later? Do clusters with a small std across blocks decay less from IS to OOS and live? How often does the "every block above 0" gate send the strategy to cash? (`std_time` in `choices_<walk>.csv` against `set_live_sharpe` in `live_<walk>.csv`, `blocks_<walk>.png`. Analysis only)
  - For each round, how does the set's Sharpe fall from IS to OOS to live? That drop is the overfitting bias measured directly (`live_decay_<walk>.png`)
  - How often does the OOS filter send the strategy to cash, and how often is the reason decay (OOS > 0 but below 0.5 × IS)? Would the rejected sets have lost in their live chunk? (`choices_<walk>.csv`, the hollow points of `live_decay_<walk>.png`. Analysis only: the rule is not changed afterwards)
  - Did the set of 5 do better live than its best model alone would have? Are the weights far from equal, or are the 5 models so alike that the weights hardly matter? (`set_live_sharpe` against `best_live_sharpe` in `live_<walk>.csv`, `weight` in `sets_<walk>.csv`. Analysis only)
  - Many short chunks (`15m`) or few long ones (`1h`): which works better, and is it the chunk length or the timeframe? (the table)
  - How much do the switches between models cost, compared with Case 1? (`cum_gross` against `cum_net`, and `round_trips`, in `live_summary.csv`)

### Step 22: Write-up and hand-in of Case 2
- [ ] `notebooks/03_rolling.ipynb`: the idea and the chunk diagram, the rules, the choices per round, live equity, the results table, analysis and limitations. Like the Case 1 notebooks, it imports from `src/` and reads the saved files in `reports/rolling/`; it doesn't rerun any stage. Runs with *Restart Kernel and Run All*
- [ ] README: the five Case 2 stages in order (the table in section 3), the Case 2 modules in the structure, and the Case 2 table. Also bring up to date what is old there: `score.py` is now `choose.py`, and the number of tests
- [ ] `reports/report.tex`: replace "next phase" with the Case 2 method and result
- [ ] Every number in the README, report, notebook and log matches `reports/rolling/`
- [ ] Every stage follows the two rules of section 3. `stages/rolling_plot.py` still defines `recluster` and `panels`: move `recluster` into `choose.py`, next to `choose_cluster` whose calls it repeats, and `panels` into `plotting/rolling.py`. The charts must come out the same. `rolling_choose` can then use `STRATEGIES` instead of its own `MODEL_CLASSES`, as `rolling_live` does
- [ ] `pytest` passes, the log is up to date, and `local` is merged into `main` through a pull request

## 7. Topics to learn and questions for my mentor

### Topics to learn

From my mentor's messages. They said IS/OOS and Monte Carlo are needed to reduce part of the overfitting bias.

| Topic | In short | Where it will be used |
|---|---|---|
| Overfitting bias | The best of many models looks better than it really is | The reason for everything below |
| In-sample / out-of-sample (IS/OOS) | Choose on one part of the data, judge on another. Case 1 does the simplest version (train and test). Walk-forward repeats the split many times | Case 2, learned by building it |
| Monte Carlo simulation | Shuffle or resample the returns or trades thousands of times to see what luck alone can produce | After Case 2: check whether a final result is better than luck, in both cases |
| Market regimes | Periods when the market behaves differently: rising, falling, sideways | After Case 2: split the results by regime. 20/50, 34/89 and 50/200 can be poor in one regime but stable overall |
| k-means clustering | Splits points into k groups: put k centres, give each point to its nearest centre, move each centre to the average of its points, repeat until nothing changes | Case 2, Step 19: finds the stable cluster in each IS chunk, then spreads the 5 models over it |
| Prediction strength | A way to choose k for clustering when there are no labels. Cluster two random halves of the data; if the clusters are real, the halves agree on which points belong together. (Held-out SSE can't choose k: it always falls as k grows) | Case 2, Step 19: chooses k in each IS chunk, so the clusters are real areas (stable in space) |
| Stability in space and time | A stable cluster is an area of similar, good models (space) that stays good through the whole period (time). My mentor's first criterion, before a high Sharpe | Case 2, Step 19: the cluster's score and the "every block above 0" gate |
| Correlation weighting | Give more weight to models that move less like the others, so the set is more diversified | Case 2, Step 19 |
| Alpha decay | An edge that gets weaker over time, for example as more traders use it. It shows as a lower Sharpe out of sample than in sample | Case 2, the OOS filter |

### Questions for my mentor

1. ~~Is "average − standard deviation of net Sharpe in a window" a good way to find a stable cluster?~~ Answered 22 Dec: my mentor usually uses k-means, and other methods are fine to try. They choose by stable cluster, then take 5-10 models from it, weighted by the correlations of the strategies in the cluster. Still open, with my default in brackets:
   - ~~k-means on which models and which features?~~ Answered 25 Dec: on IS, cluster the models on Sharpe, not the top models on their parameters. My default had been the top 10% by IS net Sharpe, on parameters only. Now: every model with enough round trips, on its parameters and net Sharpe, all scaled to 0-1 (Step 19b). Still open: should Sharpe count more than one parameter? (no: one column, like each parameter)
   - How do you choose k? (each round on IS, by prediction strength: the largest k from 2 to 12 whose clusters two random halves of the models agree on at least 80% of the time; none: cash)
   - What makes a cluster "stable"? (stable in space and in time. Time: the IS chunk cut into 4 blocks; the cluster's average net Sharpe must be above 0 in every block)
   - Which cluster is "stable"? (among clusters of at least 25 models that pass the block gate: the highest average − std across models − std across blocks, of net Sharpe)
   - Which 5-10 models of the cluster? (5 spread over it: k-means with k = 5 inside the cluster, the model nearest each centre)
   - Weights from correlation: how exactly? (`1 / average correlation with the others`, scaled to sum to 1)
2. ~~In Case 2, how much past data should each choice use?~~ Answered: 10,000 candles per chunk, IS → OOS filter → live, each round independent. ~~Is OOS only pass/fail?~~ Answered 22 Dec: check whether the metrics decay. IS Sharpe 3 → OOS Sharpe 1 still makes money, but the alpha is decaying, so drop it. Still open, with my default in brackets:
   - Drop `4h` and `1d`, which have less than 3 chunks? (yes)
   - If the set fails the OOS filter, stay in cash or take the next set? (cash)
   - How much decay is too much? (OOS net Sharpe below 0.5 × IS fails)
   - Apply the decay check to the whole set, or to each model and drop only the ones that decay? (the whole set)
   - `min_round_trips` in a chunk: Case 1's 15 scaled down (1, 2, 4), or a floor? (floor of 3)
   - Charge an exit cost when a chunk ends long? (yes)
3. Is Case 2 expected by 26 Dec, or can it come after Phase 1?

## 8. Questions your mentor may ask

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
17. In Case 2, why does only the live chunk count, and not the OOS chunk?
18. Why must each round be independent of the rounds before it?
19. Why can't you report only the best of the 6 walk-forwards?
20. If the chosen parameters jump around from round to round, what does that tell you about the strategy?
21. Why trade 5 models from the cluster instead of only the best one?
22. Why give more weight to a model that is less correlated with the others?
23. OOS made money, so why drop the set? (Alpha decay: IS Sharpe 3 → OOS 1)
24. How does k-means find clusters, and why scale the parameters before it?
25. k-means starts from random centres. How do you make sure the same run gives the same set?
26. How did you choose k? Why not cross-validation on SSE? (Held-out SSE falls for every extra centre, so it always picks the largest k)
27. Why take the largest k that passes prediction strength, not the one with the highest score? (Small k always agrees easily: two areas joined into one are found by both halves too)
28. What does "stable in time" mean, and how do you measure it before you see OOS?
29. A cluster has the highest average Sharpe but lost money in one IS block. Why not choose it?
30. A set failed the OOS filter. Why is it still run on its live chunk, and why doesn't that count? (It shows whether the filter was right. The joined result is in cash there)
31. How do you count the round trips of a set of 5 weighted models? (Add up each model's entries: the set's position is a share of the money, so it never steps from 0 to 1)

## 9. Daily log template

```
## YYYY-MM-DD (Day N)
Done:
Difficulties:
Questions:
Next:
```

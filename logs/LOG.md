## 2026-12-16 (Day 1: explore + setup data)

**Explored** ([notes on Notion](https://kindly-iridium-dc7.notion.site/c-Long-Intern-4382f45cc53e8011969ec2a3af6e66bd))
- Quantitative strategies and their 4 main types
- Key performance metrics
- Lookahead bias, transaction costs and data hygiene

**Done**
1. **Setup:** created the project structure and drafted the plan ([PLAN.md](../PLAN.md)).
2. **Data loader** ([data_loader.py](../src/data_loader.py)):
   - **Download:** daily BTC-USD prices from Yahoo Finance, 2015-01-01 to 2024-12-31 (3,653 days).
   - **Validate:** on every load, checks for duplicate, unsorted or missing dates, missing values, and zero or negative prices. The BTC-USD data passes all checks.
   - **Cache:** saves the data to a CSV file, so later runs don't download it again.
3. **Tests** ([test_data_loader.py](../tests/test_data_loader.py)): 7 tests cover caching and each validation check. All pass.

**Next**
- Explore the SMA crossover and RSI signals: how each one is calculated and when it says to buy or sell

## 2026-12-17 (Day 2: SMA/RSIS + reload Binance)

**Explored**
- **SMA and RSI:** calculated by hand on a small sample to understand how they work.
- **Missing data:** even Bitcoin has missing hours (received 61,248 of 61,368 hourly bars, 2018-2024). I fill them with `ffill`, which only uses past prices, to avoid lookahead bias.
- **Survivorship bias:** testing only Bitcoin, a coin that survived, can make the results look slightly better. The effect is smaller here because the project was only about Bitcoin from the start.
- **Corporate actions:** stock splits and dividends do not affect Bitcoin.

**Done**

First tried SMA 20/50 on daily data. It gave only 75 signals over 2015-2024, about 7-8 per year, which is too few. To test shorter timeframes, switched the data source from Yahoo Finance to Binance.

1. **Data loader** ([data_loader.py](../src/data_loader.py)): rebuilt for Binance, with the timeframe as a parameter. Downloaded BTCUSDT 2018-2024 at 15m, 30m, 1h, 4h and 1d.
2. **Strategies** ([strategies.py](../src/strategies.py)): SMA crossover and RSI, both with adjustable parameters. On 1h data, SMA 20/50 now gives about 210 signals per year.
3. **Plot** ([plotting.py](../src/plotting.py)): candlestick chart with buy/sell signals. The SMA chart is done, the RSI chart is mostly done.
4. **Tests** ([tests/](../tests)): 13 tests cover the data loader and SMA. All pass. RSI has no tests yet.
5. **Plan** ([PLAN.md](../PLAN.md)): added a search over 70 SMA models (5 timeframes × 14 SMA pairs), with separate train and test periods.

**Ongoing**
- **RSI:** writing its tests and trying other parameters. It still gives few signals: with the default 14/30/70, about 63 per year on 1h and 3 per year on 1d.

**Next**
- Finish RSI, then start the backtest engine

## 2026-12-18 (Day 3: engine + metric)

**Explored**
- **Default indicator settings:** RSI 14, ATR 14, Bollinger Bands 20, and SMA pairs 20/50, 34/89 and 50/200.

**Done**

Finished RSI, then built the backtest engine. This covers the engine and metrics steps that the plan puts on Days 5-6.

1. **RSI** ([strategies.py](../src/strategies.py), [plotting.py](../src/plotting.py)): added its tests and finished the chart. RSI now has its own panel under the price chart. Also added a Buy & Hold strategy to use as the benchmark.
2. **Costs** ([costs.py](../src/costs.py)): fee + half spread + slippage per side, in bps. Defaults: 10 + 1 + 4 = 15 bps per side.
3. **Engine** ([engine.py](../src/engine.py)): turns a signal into position, gross and net returns, and equity, bar by bar.
   - **No lookahead:** position = signal shifted by 1 bar, so a signal at a bar's close is traded at the next bar's open.
   - **Hand check:** I worked out a 5-bar example by hand first: +8.9% gross and +8.7% net at 10 bps. Without the shift the same example gives +10%. That gap is the lookahead bias.
   - **Trades list:** one row per trade, with entry and exit time and price, gross and net return, and bars held. A trade still open on the last bar is kept and marked "open".
   - **Save:** writes the bar-by-bar result and the trades list to CSV files in `reports/`.
4. **Metrics** ([metrics.py](../src/metrics.py)): cumulative return, Sharpe and max drawdown. Equity is first converted to daily values, so the metrics don't depend on the timeframe. Sharpe uses √365 because crypto trades every day.
5. **Tests** ([tests/](../tests)): 33 tests, all pass. There are 20 new ones:
   - **Engine (7):** matches the hand example; with zero cost, net equals gross; changing a future price doesn't change earlier results; shift 0 shows the lookahead; trades list cases (closed, still open, no trades).
   - **RSI (4) and Buy & Hold (1):** hand example, RSI stays between 0 and 100, bad thresholds are rejected, no lookahead.
   - **Costs (4) and metrics (4):** each checked against a small example worked out by hand.

**Next**
- Plot equity (strategy gross, strategy net, Buy & Hold) with drawdown below it
- Run SMA 20/50, RSI 14/30/70 and Buy & Hold on the train period with the same dates and costs, and compare shift 0 with shift 1

## 2026-12-19 (Day 4: config, main + plot)

**Done**

1. **Restructure:** the project now runs from one entry point, [main.py](../main.py), and every parameter is set in one config file, [setting.yaml](../setting.yaml).
2. **Workflow:** `main.py` → a stage in [stages/](../src/stages) → functions in `src/`. Stages only call functions. All the logic stays in the modules.
3. **Stages:**
   - **Data** ([data.py](../src/stages/data.py)): loads prices with `load_prices`.
   - **Backtest** ([backtest.py](../src/stages/backtest.py)): loads prices → generates the signal → sets the cost → runs the engine, which derives the position and the result → extracts the trades → saves both to CSV → prints a summary. It does the same for Buy & Hold as the benchmark.
   - **Plot** ([plot.py](../src/stages/plot.py)): draws the signal chart and the equity chart.

## 2026-12-21 (Day 5: sweep, heatmap, score)

**Done**

1. **Sweep stage** (`stages/sweep.py`): `python main.py sweep` runs every parameter combination on the train period and saves one results table per strategy and timeframe. The code is done, but the full sweep has not been run yet.
   - **Goal:** choose the best parameters for each strategy on the train period, then run them once on the test period.
   - **Train period:** 2018-08-01 to 2022-12-31. The months before it (from 2018-01-01) only warm up the indicators.
   - **Test period:** 2023-01-01 to 2024-12-31. The sweep does not use it.
   - **Parameters:** each strategy is tested on 5 timeframes (15m, 30m, 1h, 4h, 1d).

     | Strategy | Parameters | Models per timeframe | Total |
     |---|---|---|---|
     | SMA | `fast` 2-100, `slow` 3-200, with `fast` < `slow` | 14,751 | 73,755 |
     | RSI | `period` 2-30, `buy_below` 10-40, `sell_above` 60-90 | 27,869 | 139,345 |

2. **Heatmap stage** (`stages/heatmap.py`): `python main.py heatmap` turns each sweep table into one figure, so 10 tables give 10 figures. The colour shows net Sharpe on the train period.
   - **SMA:** `fast` against `slow`.
   - **RSI:** `buy_below` against `sell_above`, with one small panel for each `period`.
   - **Colours:** blue is positive, white is 0, red is negative. All 5 timeframes of a strategy share one colour scale, so their figures can be compared.
   - **Black cells:** no valid model, or fewer than 15 round trips, which is too few to trust.
   - **Trial run:** worked on smaller tables (SMA on 4h and 1d, RSI on 4h). The final figures need the full sweep.

## 2026-12-22 (Day 6: choose, final + begin )

**Explored**
- **Ways to find a stable cluster:** spatial smoothing, k-means clustering, and an explicit penalty on neighbouring models.

**Overall**
- Case 1 (Choose Once) is finished. Its code is kept only on the `Finish-Choose-Once` branch.
- Case 2 (Rolling Update) has started.

**Done: Case 1 (Choose Once)**

Pick the best model on the train period, then run it once on the test period.
1. **Full sweep:** ran all 213,100 models and drew the 10 final heatmaps.
2. **Score** (`score.py` on `Finish-Choose-Once`): scores each model by its window, the block of neighbouring models around it.
   - **Rule:** score = average net Sharpe of the window − its standard deviation.
   - **No score:** if the window is not full.
   - **Window:** SMA ±5 `fast` and ±10 `slow` (11 × 21 = 231 models). RSI ±2 on each parameter (5 × 5 × 5 = 125 models).
   - **Choose:** for each strategy, the model with the highest score across all 5 timeframes wins.
3. **Marks** (`plotting/marks.py`): on the winning timeframe's heatmap, a gold star marks the chosen model and a gold box outlines its window.
4. **Choose stage** (`stages/choose.py`): `python main.py choose` scores the sweep tables, saves the chosen models to `reports/sweeps/chosen_sma.csv` and `chosen_rsi.csv`, and saves the marked heatmaps.
5. **Chosen models** (train period, net of costs). Committed (`10c31c0`) before any test run.

   | Strategy | Timeframe | Parameters | Net Sharpe | Window average | Window std | Score | Net return | Max drawdown | Round trips |
   |---|---|---|---|---|---|---|---|---|---|
   | SMA | 4h | `fast` 14, `slow` 190 | 1.21 | 1.115 | 0.090 | 1.026 | +683% | −44% | 48 |
   | RSI | 15m | `period` 21, `buy_below` 38, `sell_above` 83 | 0.53 | 0.479 | 0.064 | 0.415 | +69% | −80% | 46 |

6. **Final stage** (`stages/final.py`): `python main.py final` runs every model in the `final` block of [setting.yaml](../setting.yaml) once on the test period (2023-01-01 to 2024-12-31, net of costs).

   | Model | Net Sharpe, train | Net Sharpe, test | Return, gross | Return, net | Max drawdown, net | Round trips | Time invested |
   |---|---|---|---|---|---|---|---|
   | SMA, chosen (14/190, 4h) | 1.21 | 1.70 | +246% | +224% | −30.8% | 21 | 62% |
   | SMA 20/50 (4h) | 0.47 | 1.38 | +173% | +138% | −25.2% | 46 | 56% |
   | RSI, chosen (21/38/83, 15m) | 0.53 | 1.81 | +370% | +341% | −24.8% | 22 | 97% |
   | RSI 14/30/70 (15m) | −0.60 | −0.19 | +62% | −18% | −37.5% | 226 | 47% |
   | Buy & Hold (4h) | 0.61 | **2.02** | +466% | +465% | −26.2% | 1 | 100% |

**Insights (Case 1)**
- **Against Buy & Hold:** both chosen models lose on net Sharpe (1.70 and 1.81 against 2.02) and on return.
- **Against the classic parameters:** both chosen models win (1.70 against 1.38, and 1.81 against −0.19), so the search beat the defaults.
- **Why:** BTC rose about 5.6 times in 2023-2024. A long-or-flat strategy only beats Buy & Hold by being out during falls, so in a mostly rising market, time out of the market cost return. SMA's drawdown was even deeper than Buy & Hold's, because it exits after part of a fall has already happened.
- **Costs:** RSI 14/30/70 makes 226 round trips, and costs turn its +62% gross into −18% net.
- **Train against test:** every model, Buy & Hold included, has a higher Sharpe on test than on train. The test market was easier; the strategies were not better. On train, which includes the falls of 2018 and 2022, SMA chosen beat Buy & Hold (1.21 against 0.61).

**Ongoing (Case 2: Rolling Update)**
1. **Sweep** ([sweep.py](../src/sweep.py)): moved the sweep code here and made it run on several CPU cores.
2. **Cleanup:** removed the files that only Case 1 needed.


## 2026-12-23 (Day 7: sweep chunks, run all models)

**Explored**
- **What "stable" means:** my mentor asked for the most stable area, not the best metric. My working definition: a cluster is stable in **space** (the good models form a real area of the matrix and are similarly good) and in **time** (the area makes money all through the IS chunk, not in one lucky stretch).
- **How to choose k for k-means:** compared a fixed k = 8, cross-validation on Sharpe, and prediction strength. Chose **prediction strength**: cluster two random halves of the models; if the clusters are real areas, the halves agree on which models belong together.

**Overall**
- Case 2 chooses again and again, each time on recent data only. Each round uses 3 chunks in a row: **IS** (choose a set of models) → **OOS** (check that it still works and has not decayed) → **live** (trade it). Only live results count.
- Steps 16-18 of the plan are done. Step 19 (choosing on IS) has started.

**Done: Case 2 (Rolling Update)**
1. **Rules** ([setting.yaml](../setting.yaml), [PLAN.md](../PLAN.md) section 6): every Case 2 rule is in a `rolling` block, committed before any Case 2 run. The rules my mentor hasn't confirmed yet are in PLAN.md section 7, each with my default.
2. **Chunks and rounds** ([rolling.py](../src/rolling.py)): 2018-08-01 to 2024-12-31 is cut into chunks of 10,000 candles, counted back from the last candle. The leftover candles at the start are not used.

   | Timeframe | Candles | Chunks | Rounds (live chunks) | Live from |
   |---|---|---|---|---|
   | 15m | 225,120 | 22 | 20 | 2019-04-19 |
   | 30m | 112,560 | 11 | 9 | 2019-11-14 |
   | 1h | 56,280 | 5 | 3 | 2021-07-31 |

   `4h` (1 chunk) and `1d` (0 chunks) can't make one round, so they are left out.
3. **Every model on every chunk** (`run_model_chunks` in [rolling.py](../src/rolling.py)): each model's signal is computed once on the full history, then the engine runs on each chunk alone, starting flat. Each row also stores the net Sharpe of the chunk's 4 time blocks, to check stability in time later.
4. **Rolling sweep stage** ([rolling_sweep.py](../src/stages/rolling_sweep.py)): `python main.py rolling_sweep` runs every model on every chunk on 18 processes and saves one table per strategy and timeframe.
   - **Trial run:** on a small matrix, 1 process and 18 processes give the same table.
   - **Timing:** 200 models on `15m` take 15s (SMA) and 31s (RSI), so the full run should take about 2.5 hours. The full run has not been done yet.
5. **Tests:** 62 tests, all pass. New ones:
   - **Chunks and rounds:** hand example (25 bars, size 10 → 2 chunks, 0 rounds); every chunk is full, chunks don't overlap, the last one ends on the last bar.
   - **Chunk runs:** the row of chunk 2 equals a run on chunk 2 alone; block Sharpes show when the money was made; changing the last chunk doesn't change earlier rows (no lookahead).

**Ongoing (Step 19: choose a set on IS)**

In each round, on the IS chunk only:
1. Keep the top 10% of models by net Sharpe.
2. Scale each parameter to 0-1 by its range, so `slow` (range 197) doesn't count twice as much as `fast` (range 98).
3. Choose k: the largest k from 2 to 12 with prediction strength ≥ 0.8. If no k passes, stay in cash.
4. Run k-means with that k. Keep clusters of at least 25 models that make money in all 4 blocks, then choose the highest score = average − std across models − std across blocks (all net Sharpe).
5. Take 5 models spread over that cluster and weight them by correlation: a model that moves less like the others gets more weight. Correlation only weights; it doesn't choose the cluster.
6. OOS filter: the set passes if its OOS net Sharpe is above 0 and at least half its IS net Sharpe. Otherwise, cash.

So far (not committed yet): added scikit-learn, removed the Case 1 window scoring, and wrote steps 2-3 (`scale_params`, `prediction_strength`, `choose_k` in [score.py](../src/score.py)) with 3 tests.

**Next**
- Run the full rolling sweep (about 2.5 hours)
- Finish Step 19: choose the cluster, pick the 5 models, weights, OOS filter
- Send my mentor the open questions in PLAN.md section 7

Day 8:
1. Choose_cluster: cluster with highest score (score = mean sharpe_net - std_space - std_time)
2. Pick set of 5 models from best cluster. Using 5-mean cluster
3. Set weight => combine
4. Edit cost => run
5. Check pass_oos

## Plan: Case 2 (Rolling Update)

Choose models again and again, each time on recent data only. Each round uses 3 chunks in a row: **IS** (choose a set of models) → **OOS** (check it has not decayed) → **live** (trade it). Only live results count.

**1. Setup**
- Period: 2018-08-01 to 2024-12-31
- Timeframes: `15m`, `30m`, `1h` (`4h` and `1d` have too few bars for one round)
- Chunk size: 10,000 bars
- SMA: `fast` 2-100 × `slow` 3-200, with `fast` < `slow` → 14,751 models
- RSI: `period` 2-30 × `buy_below` 10-40 × `sell_above` 60-90 → 27,869 models

**2. Chunks**

Chunks are counted back from the last bar, so the last chunk ends on 2024-12-31. The leftover bars at the start are not used. Rounds = chunks − 2 (round 1: IS chunk 1, OOS chunk 2, live chunk 3; each next round moves one chunk forward).

`15m`: 225,120 bars → 22 chunks, 20 rounds

| Unused | Chunk 1 | Chunk 2 | ... | Chunk 22 |
|---|---|---|---|---|
| 0 – 5,119 | 5,120 – 15,119 | 15,120 – 25,119 | ... | 215,120 – 225,119 |

`30m`: 112,560 bars → 11 chunks, 9 rounds

| Unused | Chunk 1 | Chunk 2 | ... | Chunk 11 |
|---|---|---|---|---|
| 0 – 2,559 | 2,560 – 12,559 | 12,560 – 22,559 | ... | 102,560 – 112,559 |

`1h`: 56,280 bars → 5 chunks, 3 rounds

| Unused | Chunk 1 | Chunk 2 | ... | Chunk 5 |
|---|---|---|---|---|
| 0 – 6,279 | 6,280 – 16,279 | 16,280 – 26,279 | ... | 46,280 – 56,279 |

- Each model's signal is computed once on the full history; then each chunk is backtested alone, starting flat.
- Each chunk is cut into 4 time blocks (b1-b4) to measure stability in time.

**3. IS: choose 5 models from the most stable cluster**

Four tasks, in order: **prepare the points → choose k → choose the cluster → choose 5 models.**

**3.1 Prepare the points**

Goal: keep only good models, each as a point in parameter space.
1. Drop models with too few round trips (`15m`: 3, `30m`: 3, `1h`: 4).
2. Keep the top 10% by net Sharpe.
3. Scale each parameter to 0-1 by its range, so `slow` (range 197) doesn't count twice as much as `fast` (range 98).

**3.2 Choose k (how many clusters)**

Goal: the largest k at which the clusters are real areas, not random cuts. For each k from 2 to 12:
1. Split the points at random into two halves, X and Y.
2. Run k-means on X → k centres. Group Y's points by their nearest X centre.
3. Run k-means on Y itself → Y's own groups.
4. In each of Y's own groups, measure the share of point pairs that X's centres also keep together. Keep the worst group's share.
5. Repeat steps 1-4 with 5 random splits and average → the prediction strength of k.

Choose the **largest** k with prediction strength ≥ 0.8. If no k passes, stay in cash.

**3.3 Choose the cluster**

Goal: the cluster that is most stable in space (its models are similarly good) and in time (it is good in every block).
1. Run k-means with the chosen k on the points → k clusters.
2. Drop clusters with fewer than 25 models, and clusters whose average net Sharpe is ≤ 0 in any of the 4 blocks.
3. Score each cluster that is left: **score = mean − std_space − std_time**
   - mean = average net Sharpe of its models
   - std_space = std of net Sharpe across its models
   - std_time = std of its 4 block averages
4. Choose the highest score. If no cluster is left, stay in cash.

**3.4 Choose 5 models**

Goal: 5 models spread over the cluster, not 5 copies of the best one.
1. Run k-means with k = 5 inside the chosen cluster → 5 centres.
2. For each centre, take the nearest model.

**4. Weights (on IS)**
- weight ∝ 1 / (average correlation of the model's IS daily net returns with the other 4), floor 0.1, scaled to sum to 1. Less correlated → more weight.
- Correlation only sets weights; it doesn't choose the cluster.
- Each model trades its own share of the money, with no rebalancing.

**5. OOS: check for decay**

Run the 5 models on OOS with the same weights. Pass to live only if:
- IS net Sharpe > 0
- OOS net Sharpe > 0
- OOS net Sharpe ≥ 0.5 × IS net Sharpe

Otherwise, stay in cash for that live chunk.

**6. Live**
- Trade the set that passed, unchanged.
- Join the live chunks into one equity curve and compare with Buy & Hold on the same dates (also on 2023-2024 only, to compare with Case 1).

**Exit cost (IS, OOS and live):** if a model is still long on a chunk's last bar, it pays one exit cost there, because the next chunk starts flat.

## 2026-12-25 (Day 9: Rolling update)
**Done**
1. IS phase (`choose_clusters` runs all steps)
- Turn each model into a point: its parameters x + its IS net Sharpe y, all scaled to 0-1 (`cluster_points`)
- Calculate the prediction strength of each k from 2 to 12 => choose the largest k with strength ≥ 0.8 (`choose_k`)
- Run k-means with that k on all points => k clusters, drop those with fewer than 100 models (`find_clusters`)
- Rank the clusters by the median IS net Sharpe of their models => choose up to 5 highest, median > 0 only (`rank_clusters`)
2. OOS phase (`oos_round` runs all steps for each chosen cluster)
- Replace y with the OOS net Sharpe, then cluster the models inside a chosen cluster again => subclusters (`split_on_oos`)
- Compare each subcluster's median net Sharpe on IS and on OOS (`judge_subclusters`)
- A subcluster wins if its median OOS > 0 and it lost less than 50% of its median IS. There can be several winners, or none (`judge_subclusters`)

## 2026-12-26 (Day 10: Live portfolio)
**Done**
1. Choose pairs on OOS (`make_portfolio` runs all steps for each round)
- Take the models with OOS net Sharpe > 0 in the winning subclusters, then rerun them on OOS with the exit cost => daily net returns (`daily_net_returns`)
- In each winning subcluster, choose 2 models:
  - Leader = highest OOS net Sharpe (`pick_leader`)
  - Partner = lowest correlation with the leader's daily net returns (`pick_partner`)
- Weight the pair by inverse volatility, so the steadier model gets more money (`inverse_vol_weights`)
- Split the money equally between the winning subclusters => the round's portfolio
2. Live phase (`live_round` runs each round)
- Trade the portfolio unchanged on the live chunk, each model with its own share of the money (`trade_portfolio`)
- No winning subcluster => stay in cash for that chunk (`cash`)
- Join the live chunks in order and recompute equity from 1 => one equity curve (`join_live`)
3. Compare with Buy & Hold on the same dates, with the same costs (`compare_rows`)

| Strategy | Timeframe | Rounds traded | Net Sharpe | Net Sharpe, Buy & Hold | Max drawdown | Max drawdown, Buy & Hold |
|---|---|---|---|---|---|---|
| SMA | 15m | 5 / 20 | -0.52 | 1.10 | -61.1% | -76.6% |
| SMA | 30m | 6 / 9 | 0.94 | 1.04 | -48.1% | -76.6% |
| SMA | 1h | 1 / 3 | -0.87 | 0.70 | -60.3% | -76.6% |
| RSI | 15m | 11 / 20 | 0.57 | 1.10 | -45.7% | -76.6% |
| RSI | 30m | 5 / 9 | 0.74 | 1.04 | -48.5% | -76.6% |
| RSI | 1h | 1 / 3 | -0.53 | 0.70 | -67.3% | -76.6% |

- None of the 6 beats Buy & Hold on net Sharpe. SMA 30m comes closest (0.94 against 1.04)
- All 6 have a smaller max drawdown than Buy & Hold

## 2026-12-16 (Day 1)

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

## 2026-12-17 (Day 2)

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

## 2026-12-18 (Day 3)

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

## 2026-12-19 (Day 4)

**Done**

1. **Restructure:** the project now runs from one entry point, [main.py](../main.py), and every parameter is set in one config file, [setting.yaml](../setting.yaml).
2. **Workflow:** `main.py` → a stage in [stages/](../src/stages) → functions in `src/`. Stages only call functions. All the logic stays in the modules.
3. **Stages:**
   - **Data** ([data.py](../src/stages/data.py)): loads prices with `load_prices`.
   - **Backtest** ([backtest.py](../src/stages/backtest.py)): loads prices → generates the signal → sets the cost → runs the engine, which derives the position and the result → extracts the trades → saves both to CSV → prints a summary. It does the same for Buy & Hold as the benchmark.
   - **Plot** ([plot.py](../src/stages/plot.py)): draws the signal chart and the equity chart.

## 2026-12-21 (Day 5)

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

## 2026-12-22 (Day 6)
**Exploring** Find the stable cluster
- Spatial smoothing
- K-means clustering
- Explicit neighborhood penalty

**Overall**
The finished code for Case 1 (Choose Once) is kept only on the `Finish-Choose-Once` branch.
Case 2 (Rolling Update) is still ongoing. 

**Done** Case 1 (Choose Once)
Pick the best model on the train period, then run it once on the test period.
1. **Full sweep:** ran all 213,100 models and drew the 10 final heatmaps.
2. **Score** ([score.py](../src/score.py)): scores each model by its window, the block of neighbouring models around it.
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


# Day 7:
Setup for IS
1. Make chunks with size 10000
=> 15m, 30m, 1h: 22 chunks, 11 chunks, 5 chunks
2. Run on chunk: each model (strategy  + params) run on all chunk
3. Run all models on all chunks => rolling_sweep
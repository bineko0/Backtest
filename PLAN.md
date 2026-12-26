# Phase 1 Plan: RSI and SMA Backtest

Rewritten on 25 Dec 2026 for the final Case 2 method, the **rolling update** (section 4). It replaces the first Case 2 method (one cluster, 5 weighted models, a decay check on the set). That code stays on the frozen branch `Trial-Rolling-Update`, so nothing is lost.

The goal is a **final result** for each strategy: how well it does after costs, compared with Buy & Hold.

| Case | How the parameters are chosen | Final result | Status |
|---|---|---|---|
| **1. Fixed** | Once, on train (2018-08-01 to 2022-12-31) | One run on test (2023-2024) | **Done** 22 Dec. Write-up left: Step 13 |
| **2. Rolling update** | Again in every round of 3 chunks: IS chooses up to 5 clusters, OOS keeps the parts that held up, live trades 2 models per winning cluster | The live chunks joined, up to 31 Dec 2024 | **Now**: Steps 19-27 |

| Branch | Holds | Rule |
|---|---|---|
| `local` | Case 2 | All work happens here. `main` has had the same code since PR #16 |
| `Finish-Choose-Once` | Case 1's code (`sweep`, `heatmap`, `choose` and `final` stages) | Frozen. Step 13 works on a new branch made from it |
| `Trial-Rolling-Update` | The first Case 2 method | Frozen |

Dates: Day 1 is Wed 16 Dec 2026; 10 working days, Monday to Saturday; Phase 1 ends Sat 26 Dec.

## 1. What "done" means

| Deliverable | Finished when | Status |
|---|---|---|
| Two strategies | RSI and SMA Crossover each turn prices into a signal, and tests pass | Done |
| Backtest engine | One engine runs both strategies and returns trades, PnL, a summary and a plot | Done |
| Parameter search | Every model of the SMA and RSI matrices is run, and the choice comes from stable clusters by a rule written down in advance | Done for Case 1. Case 2: Steps 19-23 |
| Final result, Case 1 | The chosen models are run once on test (table in section 3) | Done |
| Final result, Case 2 | Each walk-forward's live chunks are joined and compared with Buy & Hold on the same dates | Steps 25-26 |
| Performance analysis | Notebooks explain each final result: cumulative return, Sharpe and max drawdown, gross and net, against Buy & Hold | Steps 13 and 27 |
| Also due | A before/after lookahead example, a documented repo, daily logs | Step 13, and every day |

## 2. Setup shared by both cases

| Decision | Value | Why |
|---|---|---|
| Asset and data | BTCUSDT spot, Binance public files, 2018-01-01 to 2024-12-31. Bars in UTC, labelled by **open** time | 2018 is the pair's first full year |
| Direction | Long or flat (position 1 or 0) | No short selling |
| Execution | `position = signal.shift(1)`: decided at the close of bar t, filled at the open of bar t+1. Only the engine shifts | No lookahead |
| Costs | 15 bps per side (fee 10, half-spread 1, slippage 4), charged on every change in position | An assumption, kept adjustable |
| Sharpe | Daily returns at every timeframe, risk-free rate 0, × √365 | One rule for every timeframe. Crypto trades every day |
| SMA matrix | `fast` 2-100, `slow` 3-200, only `fast < slow`: **14,751 models** per timeframe | My mentor's matrix |
| RSI matrix | `period` 2-30, `buy_below` 10-40, `sell_above` 60-90: **27,869 models** per timeframe | Every combination is valid |
| Signals | Always computed on the full history from 2018-01-01, then cut to the period or chunk | The averages are filled before any scored bar |

`fast`, `slow` and `period` count bars, not days. SMA 20/50 on `1h` and SMA 20/50 on `1d` are different strategies.

## 3. Case 1: parameters chosen once (done)

The rule, fixed before the search: drop models with fewer than 15 round trips on train. Score each model by the average − std of net Sharpe in a window around it (SMA `fast` ± 5 and `slow` ± 10, RSI ± 2 on each parameter). Choose the highest score over all five timeframes, then run it once on test.

| Model | Net Sharpe, train | Net Sharpe, test | Cum. return, gross | Cum. return, net | Max DD, net | Round trips | Time invested |
|---|---|---|---|---|---|---|---|
| SMA, chosen (14/190, `4h`) | 1.21 | 1.70 | 246% | 224% | -30.8% | 21 | 62% |
| RSI, chosen (21/38/83, `15m`) | 0.53 | 1.81 | 370% | 341% | -24.8% | 22 | 97% |
| SMA, default (20/50, `1h`) | 0.26 | 0.85 | 220% | 65% | -36.0% | 222 | 55% |
| RSI, default (14/30/70, `1h`) | -0.43 | 0.25 | 29% | 6% | -23.8% | 65 | 44% |
| Buy & Hold (`1h`) | 0.61 | **2.02** | 466% | 465% | -26.2% | 1 | 100% |

Every column after the first Sharpe is measured on test.

- Both chosen models lose to Buy & Hold on test (1.70 and 1.81 against 2.02), but beat the defaults (0.85 and 0.25), so the search was worth doing.
- 2023-2024 rose strongly (Buy & Hold +465%). A long-or-flat strategy only gains on Buy & Hold by being out during falls, so time out of the market mostly cost return.
- Every model has a higher Sharpe on test than on train, Buy & Hold included: the market was easier, the strategies did not get better. On train, which includes the falls of 2018 and 2022, SMA chosen beat Buy & Hold (1.21 against 0.61).

### Step 13: Wrap-up of Case 1

Case 1's code is no longer on `main` or `local`. Make a new branch from `Finish-Choose-Once`, and never commit to that branch itself.

- [ ] Lookahead demo: SMA 20/50 on `1h` with `--set engine.shift=0` against shift 1, saved. Expected on train: net Sharpe 0.87 against 0.26
- [ ] `notebooks/01_sma.ipynb` and `02_rsi.ipynb`: the idea and parameters, data and costs, signals, default run against Buy & Hold, the lookahead demo, the search and chosen model, the final result, analysis and limitations. They import from `src/` and read `reports/`, and rerun nothing. *Restart Kernel and Run All* works
- [ ] README and `reports/report.tex` describe Case 1 and its final result. Every number matches `reports/final/final_test_summary.csv`
- [ ] The Day 6 log gets a line with the `1h` defaults of the table above
- [ ] A fresh clone works from the README alone, and `pytest` passes there

## 4. Case 2: the rolling update

### 4.1 Rounds and chunks

My mentor's point: when the market changes, the good area of the matrix moves, so the parameters should move with it. Case 2 chooses again and again, each time on recent data only.

The data of one timeframe is cut into chunks of **10,000 candles**, counted back from the last candle of 2024. Each round uses three chunks in a row:

```
chunk:    1      2      3      4      5
round 1: [ IS ][ OOS ][LIVE]
round 2:        [ IS ][ OOS ][LIVE]
round 3:               [ IS ][ OOS ][LIVE]
result:                [ L3 ][ L4 ][ L5 ]   joined into one equity curve
```

| Timeframe | Candles | One chunk | Chunks | Unused at start | Rounds = live chunks | Live from |
|---|---|---|---|---|---|---|
| `15m` | 225,120 | ~104 days | 22 | 5,120 | 20 | 2019-04-19 16:00 |
| `30m` | 112,560 | ~208 days | 11 | 2,560 | 9 | 2019-11-14 00:00 |
| `1h` | 56,280 | ~417 days | 5 | 6,280 | 3 | 2021-07-31 00:00 |
| `4h`, `1d` | 14,070, 2,345 | | 1, 0 | | 0 | not possible |

SMA and RSI run separately on each of the 3 timeframes, so there are **6 walk-forwards**, named `<sma|rsi>_<tf>` (for example `rsi_15m`).

- Each chunk is run on its own, starting flat. Each round is independent: it uses nothing chosen in an earlier round.
- A chunk is never traded with a choice made on that same chunk. The OOS chunk helps decide, so it is not clean either. **Only live results count.**
- Each model has one **height** per chunk: its net Sharpe there. Step 18 already saved every model's height on every chunk, so the three phases below read those tables. Only the models that are weighted or traded are run again.

### 4.2 The three phases of a round

```
IS chunk    every usable model ── k-means ──> clusters of ≥ 100 models
                                ── median IS Sharpe > 0, best first, at most 5 ──> chosen clusters
OOS chunk   each chosen cluster ── k-means again ──> sub-clusters of ≥ 100 models
                                ── median OOS > 0 and more than half of median IS ──> winning clusters
            each winning cluster ──> leader (highest OOS Sharpe) + partner (lowest correlation with it)
                                ──> weights: inverse volatility in the pair, equal money per winning cluster
LIVE chunk  trade that portfolio unchanged, or stay in cash ──> the result
```

**IS: choose up to 5 good areas** (Step 21)
1. Take every model with enough round trips on the IS chunk (a **usable** model).
2. Make each model a point: each parameter scaled to 0-1 by its range in the matrix, plus its IS net Sharpe scaled to 0-1. Two models in the same cluster then have close parameters **and** close Sharpes.
3. Run k-means on these points, with k chosen by prediction strength. Drop clusters with fewer than 100 models.
4. Score each cluster by the **median** IS net Sharpe of its models. Keep the clusters whose median is > 0, highest first, at most 5. These are the **chosen clusters**.
5. If no k passes, or no cluster is left, stay in cash for this round's live chunk.

**OOS: keep the areas that held up** (Step 22). For each chosen cluster:
1. Take its models that are usable on the OOS chunk, and make each one a point again: parameters plus OOS net Sharpe.
2. Run k-means inside the chosen cluster, with k chosen by prediction strength, and drop sub-clusters with fewer than 100 models. If none is left, the chosen cluster stays whole as one sub-cluster, as long as it has at least 100 models.
3. A sub-cluster **wins** if its median OOS net Sharpe is > 0 **and** more than half its median IS net Sharpe (IS 1.4 needs OOS above 0.7). Both medians are taken over the sub-cluster's own models.
4. If no sub-cluster wins in any chosen cluster, stay in cash.

**Live portfolio: 2 models per winning cluster** (Step 23, decided on OOS, before live)
1. **Leader**: the model with the highest OOS net Sharpe in the winning cluster.
2. **Candidates** for the partner: the cluster's other models with OOS net Sharpe > 0.
3. **Partner**: the candidate whose OOS daily net returns have the lowest correlation with the leader's.
4. **Weights**: inside the pair, by inverse volatility of OOS daily net returns. Across pairs, equal money per winning cluster.
5. Trade the portfolio on the live chunk with nothing changed (Step 25).

### 4.3 Example of one round

The numbers are made up to show the rules. Take SMA on `1h`, round 1: IS = chunk 1, OOS = chunk 2, live = chunk 3.

**IS**: prediction strength gives k = 5.

| Cluster | Models | Median IS net Sharpe | Result |
|---|---|---|---|
| A | 2,100 | 1.4 | chosen |
| B | 1,800 | 1.1 | chosen |
| C | 1,500 | 0.9 | chosen |
| D | 3,000 | -0.3 | out: median ≤ 0 |
| E | 60 | 2.5 | out: fewer than 100 models, however good |

**OOS**: each chosen cluster is split again. Drop = (IS − OOS) / IS, the share of its median IS that a sub-cluster lost.

| Sub-cluster | Models | Median IS | Median OOS | Drop | Result |
|---|---|---|---|---|---|
| A1 | 900 | 1.5 | 1.3 | 13% | **wins** |
| A2 | 1,100 | 1.3 | 0.2 | 85% | out: lost more than half |
| B (no k: kept whole) | 1,750 | 1.1 | 0.9 | 18% | **wins** |
| C1 | 700 | 0.9 | 1.4 | -56% | **wins**: doing better on OOS is fine |
| C2 | 650 | 0.8 | -0.1 | 113% | out: median OOS ≤ 0 |
| C3 | 40 | | | | out: fewer than 100 models |

A had 2,100 models on IS. 100 of them had too few round trips on OOS, so A1 + A2 = 2,000.

**Live portfolio**: 3 winning clusters, so each gets 1/3 of the money. For A1:

| Model | Role | OOS net Sharpe | Correlation with the leader | Daily vol | Weight in the pair | Weight |
|---|---|---|---|---|---|---|
| 30/120 | leader: highest OOS Sharpe in A1 | 2.10 | 1 | 1.5% | (1/1.5) / (1/1.5 + 1/1.0) = 0.40 | 0.40 / 3 = 0.133 |
| 44/180 | partner: lowest correlation | 1.10 | 0.41 | 1.0% | 0.60 | 0.200 |

B and C1 give two more pairs, so the live portfolio holds 6 models and the weights add up to 1.

### 4.4 Rules, fixed before the first run

The rules marked * are defaults I set where the plan didn't say. They are in section 8 for my mentor, but the work goes ahead with them.

| Decision | Rule | Why |
|---|---|---|
| Period | 2018-08-01 to 2024-12-31. Signals still use the full history from 2018-01-01 | The same as Case 1 train + test, with the same warm-up |
| Chunks | 10,000 candles, counted back from the last candle. The leftover candles at the start are not used | The last live chunk ends on the last date |
| Timeframes | `15m`, `30m`, `1h` | `4h` and `1d` have fewer than 30,000 candles, so not even one round |
| Matrices | The `sweep` block: the same as Case 1 | Only the method changes, so the two cases can be compared |
| Usable model in a chunk | At least `min_round_trips` round trips there (`15m`: 3, `30m`: 3, `1h`: 4), and a net Sharpe | A Sharpe that rests on one or two trades is luck |
| Each chunk run | The engine on the chunk alone, starting flat | IS, OOS and live are measured the same way |
| Points for k-means | Each parameter scaled to 0-1 by its range in `sweep` (`fast`: (fast − 2) / 98). Net Sharpe scaled to 0-1 by the **5th and 95th percentile** of the chunk's usable models, and clipped to 0-1 * | Without scaling, `slow` (range 197) counts twice as much as `fast` (range 98). For the Sharpe, the min and max are set by a few extreme models. On chunk 1 of SMA `15m`, the net Sharpes run from -37.3 to 0.05, but 90% of them are between -6.47 and -0.57. Scaled by min and max, those 90% fill only 16% of the column, and k-means cut chunk 1 into near-equal slices of the grid (1,442 to 1,918 models): it ignored the Sharpe. Scaled by the 5th and 95th percentile, they fill the whole column, and the cluster sizes vary from 724 to 1,798 because the Sharpe shapes them. (Checked on chunk 1 only, which is never an OOS or live chunk) |
| k | Each time k-means runs, on IS and on OOS: try k = 2 to 12, and take the **largest k with prediction strength ≥ 0.8** (5 random half-splits). `n_init=10`, `random_state=0` | Prediction strength: if the clusters are real areas, two random halves of the models agree on them. The fixed seed gives the same clusters every run |
| Cluster size | Clusters with fewer than 100 models are dropped, on IS and on OOS | At least 100 models with close parameters and close Sharpes are an area, not luck |
| Chosen clusters (IS) | Clusters of ≥ 100 models whose median IS net Sharpe is > 0 *, highest median first, at most 5 | The median isn't moved by a few extreme models: Sharpes 0.1, 0.2, 0.2, 0.3 and 4.0 have a mean of 0.96 but a median of 0.2. An area that loses money in its median is not a good area |
| OOS points | The chosen cluster's models that are usable on the OOS chunk *. Their OOS net Sharpe is scaled by the 5th and 95th percentile of the whole OOS chunk's usable models * | The same ruler as IS: "close" means the same thing in both phases |
| Too few to split * | If k-means leaves no sub-cluster of 100 models (fewer than 200 models, no k, or every piece too small), the chosen cluster stays whole as one sub-cluster, if it has at least 100 models | A good area isn't thrown out just because it's small |
| Winning sub-cluster | Median OOS net Sharpe > 0 * **and** drop < 0.5, with drop = (median IS − median OOS) / abs(median IS): it must lose less than half, so exactly half is out. Both medians are over the sub-cluster's own models * | The drop is relative because the same gap weighs differently: losing 0.4 is 20% of an IS median of 2.0, but 80% of 0.5. It is only checked downward, so doing better on OOS is fine. A sub-cluster's own median IS can be ≤ 0 although its chosen cluster's is > 0. That is why the drop uses abs, and why "OOS > 0" is needed: IS -0.4 → OOS -0.1 is a rise, but it still loses money. Using the same models on both chunks makes it a clean decay check |
| Leader | The model with the **highest OOS net Sharpe** in the winning cluster | The best model of an area that held up on IS and OOS. It is chosen on OOS, so live stays clean. As the best of 100 or more models, part of its OOS Sharpe is luck: expect a lower Sharpe in live (Step 26 measures it) |
| Partner candidates | The winning cluster's other models with OOS net Sharpe > 0 * | The least correlated model is often a weak one, so the partner must have made money on OOS too. The median is > 0, so at least half the cluster (50 or more models) qualifies |
| Partner | The candidate with the lowest correlation of OOS daily net returns with the leader * | Diversification inside a good area. A negative correlation counts as lowest |
| Weights in a pair | Inverse volatility of OOS daily net returns: `w ∝ 1 / std`, scaled to sum to 1 | Each model brings about the same risk: the calmer one gets more money |
| Weights across pairs | Equal money per winning cluster * | Every area that held up counts the same |
| How a portfolio trades | Each model trades its own weight of the money from the start of the live chunk, with no rebalancing. Portfolio equity = Σ weight × model equity | Like separate accounts: no hidden rebalancing costs |
| End of a chunk | If a traded or rerun model is long on the chunk's last bar, it pays one exit cost there | The next chunk starts flat, so the position is sold. The sweep tables used for clustering don't charge it, so every model is clustered the same way |
| Cash | No k on IS, no chosen cluster, or no winning cluster: cash for that live chunk | No stable area, no trade |
| Reporting | All 6 walk-forwards, and each one cut to 2023-2024 | Reporting only the best walk-forward would be a choice made on live data. Case 1 can only be compared on the same dates |

**The sweep tables hold every chunk's results, live chunks included.** So the rules are committed (Step 19) before any new stage runs, and no rule changes after that. Fixing a bug so the code does what a rule says is fine; changing a rule after seeing results is not.

**One change after that commit, on 25 Dec:** the allowed drop is now relative (less than half of the median IS), not an absolute gap (IS − OOS < 0.5). It is the first method's OOS test again, applied to medians, but losing exactly half now fails (it used to pass). A `1h` trial of IS and OOS on a copy had already been run with the old rule, but no live chunk had been traded with this method. On that trial both rules choose the same winners.

### 4.5 Words used in this plan

| Word | Meaning |
|---|---|
| Height | A model's net Sharpe on one chunk |
| Usable model | A model with enough round trips and a net Sharpe on that chunk |
| Chosen cluster | One of the up to 5 IS clusters kept |
| Sub-cluster | A piece of a chosen cluster, found by clustering again on OOS |
| Winning cluster | A sub-cluster that held up on OOS |
| Leader | The winning cluster's model with the highest OOS net Sharpe |
| Partner | The candidate least correlated with the leader on OOS. Leader and partner are the 2 models traded from a winning cluster |
| Portfolio | All pairs of one round, with their weights |
| Walk-forward | One strategy on one timeframe, all its rounds, for example `rsi_15m` |

## 5. Code structure

```
main.py              the only file you run: python main.py data | backtest | plot | all
                     | rolling_sweep | rolling_is | rolling_oos | rolling_pairs | rolling_plot | rolling_live | rolling_live_plot
setting.yaml         every parameter: data, periods, strategy, costs, engine, sweep grids, rolling rules
src/
  config.py          read setting.yaml into a dict, with --set KEY=VALUE overrides
  data_loader.py     download prices from Binance at any timeframe, cache and check them
  strategies.py      the strategies (SMACrossover, RSIStrategy, BuyAndHold) and STRATEGIES (name -> class)
  costs.py           one cost rate per side: fee + half-spread + slippage
  engine.py          signal -> position -> returns -> equity, and the trades list
  metrics.py         cumulative return, Sharpe, drawdown, one summary row per run
  save.py            read and write every file in reports/
  sweep.py           build the models of a matrix and run them on many cores
  rolling.py         cut the data into chunks, make the rounds, run every model on every chunk
  clustering.py      (Steps 19-20) turn one chunk's models into points and split them into k-means clusters
  in_sample.py       (Step 21) IS: choose up to 5 clusters, highest median first
  out_of_sample.py   (Step 22) OOS: split each chosen cluster again and keep the sub-clusters that held up
  pairs.py           (Step 23) the live portfolio: leader + least correlated partner per winning cluster, weights
  portfolio.py       (Steps 19, 23, 25) run models on one chunk with the exit cost, and combine them by weight
  live.py            (Step 25) trade each round's live chunk (portfolio or cash), and join the live chunks
  compare.py         (Step 25) the joined live result against Buy & Hold on the same dates
  plotting/
    style.py         dark theme and figure size, shared by every chart
    candles.py       candlestick chart
    signals.py       buy/sell markers, SMA lines, RSI panel
    equity.py        equity and drawdown against Buy & Hold
    clusters.py      (Step 24) one round's clusters on the parameter plane
    rounds.py        (Step 24) one point per round: clusters chosen and won, medians IS -> OOS, portfolio parameters
    live.py          (Step 26) round edges and cash rounds on the live chart, OOS against live Sharpe per round
  stages/            one file per stage, each has only run(cfg)
    data.py          load or download prices
    backtest.py      one strategy on one period -> reports/results/, reports/trades/
    plot.py          candles + signals -> reports/figures/
    rolling_sweep.py every model on every chunk -> reports/rolling/sweeps/
    rolling_is.py    (Step 21) IS of every round
    rolling_oos.py   (Step 22) OOS of every round
    rolling_pairs.py (Step 23) the live portfolio of every round
    rolling_plot.py  (Step 24) charts of the choices
    rolling_live.py  (Step 25) trade the live chunks, join them, compare with Buy & Hold
    rolling_live_plot.py (Step 26) charts of the live result
tests/               one test file per module: test_<module>.py
notebooks/           01_sma.ipynb, 02_rsi.ipynb (Case 1, Step 13), 03_rolling.ipynb (Step 27)
reports/
  figures/ results/ trades/ summary/   one model on one period (backtest and plot stages)
  rolling/           Case 2: sweeps/ and members/ (big, git-ignored, rebuilt by the stages), the files of each stage, equity/, figures/
  report.tex         written report
logs/LOG.md          daily log
```

**Two rules for every file:**

1. **Stages only call functions defined in `src/`.** A stage has only `run(cfg)`. It reads its values from `cfg`, loops over timeframes, strategies and rounds, calls functions from `src/`, saves through `save.py` and prints progress. It defines no functions and holds no rule logic, and nothing is hard-coded in it. Modules in `src/` only define functions and classes: importing them runs nothing.
2. **Every code file has one clear goal.** Its name says the goal, its first line (the module docstring) states it in one sentence, and every function in it serves that goal. Section 5's tree lists each goal. A new job goes into a new file with its own test file, so no file keeps growing.

Case 2 runs as seven stages, in this order. Each one reads only prices and the files of the stages before it, so a later stage can be rerun without the slow ones.

| Stage | Step | Calls | Reads | Writes, in `reports/rolling/` |
|---|---|---|---|---|
| `rolling_sweep` | 18, done | `rolling`, `sweep` | prices | `sweeps/<walk>.csv` |
| `rolling_is` | 21 | `in_sample` (which uses `clustering`) | `sweeps/` | `is_clusters_<walk>.csv`, `members/is_<walk>.csv` |
| `rolling_oos` | 22 | `out_of_sample` (which uses `clustering`) | `sweeps/`, `members/is_` | `oos_clusters_<walk>.csv`, `members/oos_<walk>.csv` |
| `rolling_pairs` | 23 | `pairs` (which uses `portfolio`, `sweep.run_parallel`) | prices, `members/oos_`, `oos_clusters_` | `portfolio_<walk>.csv` |
| `rolling_plot` | 24 | `plotting/clusters`, `plotting/rounds` | `members/`, `is_clusters_`, `oos_clusters_`, `portfolio_` | `figures/` |
| `rolling_live` | 25 | `live` (which uses `portfolio`), `compare` | prices, `portfolio_` | `live_<walk>.csv`, `equity/`, `live_summary.csv` |
| `rolling_live_plot` | 26 | `plotting/live`, `plotting/equity` | `live_`, `equity/` | `figures/` |

`sweeps/` and `members/` are large and git-ignored; rerunning the stages rebuilds them. The other files are small and committed: they record what was chosen, and when.

The loop for each step:

1. Write down the input, the output and one small example worked out by hand.
2. Turn that example into a test.
3. Write the code until the test passes.
4. Explain each line aloud without help. Rewrite or look up anything you can't explain, including AI-written code.
5. Commit on `local` and add a log entry.

## 6. Steps for Case 2

### Done: Steps 14-18 (still used)

| Step | What | Where |
|---|---|---|
| 14 | Search on many cores: `make_sma_models`, `make_rsi_models`, `run_parallel` (results in model order; `n_jobs` 1 = no pool). SMA `4h`: 62 s on 1 process, 14 s on 12. `n_jobs: 12` in `setting.yaml` | `sweep.py` |
| 15 | Case 1-only code removed from `local` (commit "Remove Case 1-only code") | |
| 16 | A `rolling` block in `setting.yaml`. Step 19 rewrites it | `setting.yaml` |
| 17 | `make_chunks` (full chunks only, counted back from the last bar) and `make_rounds` (IS chunk k, OOS k+1, live k+2) | `rolling.py` |
| 18 | `run_model_chunks`: each signal once on the full history, then the engine on each chunk alone. Stage `rolling_sweep`. **Full run done 25 Dec**: 6 tables, for example SMA `15m` 14,751 × 22 = 324,522 rows and RSI `15m` 27,869 × 22 = 613,118 rows | `rolling.py`, `stages/rolling_sweep.py` |

The old Steps 19-21 (the first method) are replaced by the steps below. Log entries before 25 Dec that say "Step 19" mean the old one.

**Never rerun `rolling_sweep` as a trial.** It saves over `sweeps/<walk>.csv`, the tables of the 2.5-hour full run.

### Step 19: Remove the old method, write the new rules

Code that only the old method uses is deleted. Functions the new method reuses move, unchanged unless noted, into new files named after their goal.

| Old file | Function | Goes to |
|---|---|---|
| `choose.py` | `scale_params`, `prediction_strength`, `choose_k` | `clustering.py`, unchanged |
| `choose.py` | `top_models`, `choose_cluster`, `pick_set` | deleted, with `choose.py` |
| `after_choose.py` | `close_out`, `combine` | `portfolio.py`, unchanged |
| `after_choose.py` | `run_chosen_models` | `portfolio.py` as `run_on_chunk(strategy, prices, start, end, cost_rate)`: one model instead of a list, so `run_parallel` can call it |
| `after_choose.py` | `set_weights`, `passes_oos` | deleted, with `after_choose.py` |
| `run.py` | `run_round` | deleted, with `run.py` |
| `rolling.py` | the 4 time blocks in `run_model_chunks` (`n_blocks`, `sharpe_net_b1` to `b4`) | deleted. The saved tables keep these 4 columns, but nothing reads them. No rerun is needed: the other columns don't change |
| `stages/rolling_choose.py`, `stages/rolling_plot.py`, `plotting/rolling.py` | | deleted. `rolling_plot` comes back in Step 24 with the new charts |
| `tests/` | `test_choose.py` becomes `test_clustering.py` (the tests of the moved functions). `test_after_choose.py` becomes `test_portfolio.py` (`close_out`, `combine`, and `run_chosen_models` rewritten for `run_on_chunk`). The tests of everything deleted go, including `test_run.py` and the block test in `test_rolling.py` | |
| `reports/rolling/` | `choices_*`, `sets_*` and `figures/` of the old trial | deleted. `sweeps/` stays |

- [x] Before deleting a function, search for its name to see what still uses it
- [x] Move and delete as in the table. `main.py` loses `rolling_choose` and `rolling_plot`. `rolling_sweep` no longer passes `n_blocks`. `test_live.py` imports `combine` from `portfolio`
- [x] Every file in `src/`, `src/plotting/` and `src/stages/` starts with a one-line docstring that says its goal. Missing now: `costs.py`, `data_loader.py`, `engine.py`, `live.py`, `metrics.py`, `strategies.py`, `sweep.py`
- [x] A search for `top_models`, `choose_cluster`, `pick_set`, `set_weights`, `passes_oos`, `run_round`, `after_choose`, `n_blocks` and `sharpe_net_b` in `src/`, `tests/` and `main.py` finds nothing
- [x] `pytest` passes. **Commit** "Remove the old Case 2 method"
- [x] Replace the `rolling` block in `setting.yaml`:

  ```yaml
  rolling:                      # Case 2: rolling update, chunks counted back from the last candle
    period: ["2018-08-01", "2024-12-31"]
    chunk_size: 10000           # candles per chunk
    data_frequency: [15m, 30m, 1h]
    min_round_trips: {15m: 3, 30m: 3, 1h: 4}   # fewer round trips in a chunk: the model sits out that chunk
    sharpe_scale: [0.05, 0.95]  # net Sharpe -> 0-1 by these quantiles of the chunk's usable models, clipped
    k_range: [2, 12]            # k-means tries k = 2, 3, ... 12, on IS and on OOS
    ps_threshold: 0.8           # the largest k with prediction strength >= this wins
    ps_splits: 5                # random half-splits averaged in the prediction strength
    min_cluster_size: 100       # smaller clusters are dropped, on IS and on OOS
    max_chosen: 5               # IS keeps at most this many clusters, highest median first
    max_drop: 0.5               # OOS: a sub-cluster wins if it loses less than this share of its median IS, and median OOS > 0
    compare: ["2023-01-01", "2024-12-31"]   # also report the live result on these dates only
  ```

  The matrices are read from the `sweep` block. Their first and last values also scale the parameters.
- [x] `test_config.py`, rewrite `test_rolling_block_is_valid`: every timeframe has a `min_round_trips`; `k_range` starts at 2 or more; `0 < ps_threshold <= 1`; `0 <= sharpe_scale[0] < sharpe_scale[1] <= 1`; `min_cluster_size >= 2`; `max_chosen >= 1`; `max_drop > 0`; none of the old keys (`top_share`, `n_blocks`, `n_models`, `min_avg_corr`, `oos_min_sharpe`, `oos_min_ratio`) is left, so no old code can use them by mistake
- [ ] README: the structure and the Case 2 stages
- [x] **Commit** "Rules of the rolling update" (`setting.yaml`, `test_config.py`, `PLAN.md`) before any new stage runs. The commit time proves the rules came first

### Step 20: Models to clusters (`clustering.py`)

Goal of the file: *turn one chunk's models into points and split them into k-means clusters, with k chosen by prediction strength and small clusters dropped.* IS and OOS both use it.

| Function | Input → output |
|---|---|
| `usable_models(chunk_rows, min_round_trips)` | The rows of one chunk → only the models with at least `min_round_trips` round trips and a net Sharpe (`drop_rare_models`, then drop NaN) |
| `scale_params(table, ranges)` | moved in Step 19: each parameter to 0-1 by its range |
| `sharpe_bounds(sharpe, quantiles)` | The net Sharpes of a chunk's usable models → (low, high) = their 5th and 95th percentile |
| `cluster_points(table, sharpe, ranges, low, high)` | → one point per model: the scaled parameters, then `((sharpe − low) / (high − low)).clip(0, 1)` |
| `prediction_strength(points, k, n_splits, seed)` | moved in Step 19 |
| `choose_k(points, k_range, threshold, n_splits)` | moved in Step 19: the largest k whose prediction strength reaches the threshold, or `None` |
| `find_clusters(points, k_range, ps_threshold, ps_splits, min_size)` | → `(k, labels)`: `choose_k`, then k-means with that k (`n_init=10`, `random_state=0`). Points in a cluster with fewer than `min_size` points get label -1. No k: `(None, all -1)` |

Hand examples, each one a test:

- [x] `usable_models`: rows with (round trips, net Sharpe) = (5, 1.2), (2, 3.0), (7, NaN), (3, -0.4) and `min_round_trips` 3 keep only 1.2 and -0.4
- [x] `sharpe_bounds`: the Sharpes 0, 1, 2, ... 20 with `[0.05, 0.95]` give (1, 19)
- [x] `cluster_points`, with low -2 and high 2: SMA 20/50 at Sharpe 1.0 → [0.184, 0.239, 0.75]; 90/150 at Sharpe -5 → [0.898, 0.746, 0] (clipped); 92/155 at Sharpe 3 → [0.918, 0.772, 1] (clipped). In parameters alone, 90/150 and 92/155 are 0.03 apart. With the Sharpe column they are 1.0 apart, so k-means keeps the loser out of the winner's cluster
- [x] `find_clusters`: three tight blobs far apart, with 150, 150 and 40 points, and `min_size` 100 → k = 3. The 40 points get -1, and the other two blobs get two different labels. With `ps_threshold` 1.01 → k `None` and every label -1
- [x] The moved tests of `scale_params`, `prediction_strength` and `choose_k` still pass

### Step 21: IS, choose up to 5 clusters (`in_sample.py`, `stages/rolling_is.py`)

Goal of the file: *IS: cluster the usable models of the IS chunk and choose up to 5 clusters, highest median first.*

| Function | Input → output |
|---|---|
| `rank_clusters(sharpe, labels, max_chosen)` | → one row per cluster (label ≥ 0): `cluster`, `size`, `median_is`, `chosen`. `chosen` is True for the clusters with median > 0, highest first, at most `max_chosen` |
| `choose_clusters(is_rows, ranges, min_round_trips, rolling)` | The IS chunk's rows of the sweep table → `(k, members, clusters)`. `members`: every usable model, with its parameters, `is_sharpe`, `cluster` (-1 = in no cluster of 100) and `chosen`. `clusters`: `rank_clusters`'s table. `rolling` is `cfg["rolling"]` |

Both tables always have their columns, even with no rows, so a later stage can filter them by round.

- [x] `rank_clusters`: labels [0, 0, 0, 1, 1, 1, 2, 2, -1] with Sharpes [1.0, 1.2, 0.8, 0.3, 0.5, 0.4, -0.2, -0.1, 5.0] give cluster 0: 3 models, median 1.0; cluster 1: 3 models, median 0.4; cluster 2: 2 models, median -0.15. The -1 model is ignored, even with Sharpe 5.0. With `max_chosen` 5, clusters 0 and 1 are chosen (2's median is ≤ 0). With `max_chosen` 1, only cluster 0
- [x] `choose_clusters` on four blobs of SMA models with 10 round trips each, `k_range` [4, 4] so the test is about the ranking and not about k, `min_cluster_size` 100:
  - A: `fast` 10-19 × `slow` 100-111 = 120 models, Sharpe alternating 0.9 and 1.1
  - B: `fast` 60-69 × `slow` 150-161 = 120 models, Sharpe 0.4 and 0.6
  - C: `fast` 30-39 × `slow` 40-51 = 120 models, Sharpe -1.1 and -0.9
  - D: `fast` 80-84 × `slow` 180-189 = 50 models, Sharpe 3.0

  → `clusters` has 3 rows (A, B, C) and A and B are chosen. D's models have cluster -1: the best Sharpes, but fewer than 100 models. With `max_chosen` 1, only A. With `ps_threshold` 1.01: k is `None`, every model has cluster -1, and `clusters` is empty
- [x] `save.py`: `save_members(table, name)` and `load_members(name)`, for the big tables in `reports/rolling/members/`. Add `reports/rolling/members` to `.gitignore`
- [x] Stage `rolling_is`, `run(cfg)`: for each timeframe and strategy, load the sweep table and make the rounds with `make_rounds(table["chunk"].max())`. For each round, call `choose_clusters` on the rows with `chunk == round["is"]` and add `round` and `k`. Save `members/is_<walk>.csv` (`save_members`) and `is_clusters_<walk>.csv` (`save_rolling_rows`). Print the number of rounds with at least one chosen cluster, and the time. In `main.py`, not in `all`
- [x] Time one round of `rsi_15m` first (21,609 usable models on chunk 1). One round of SMA took about 10 s for prediction strength on chunk 1

### Step 22: OOS, keep what held up (`out_of_sample.py`, `stages/rolling_oos.py`)

Goal of the file: *OOS: split each chosen cluster again on its OOS Sharpe, and keep the sub-clusters that held up.*

| Function | Input → output |
|---|---|
| `split_on_oos(members, oos_rows, ranges, min_round_trips, rolling)` | One chosen cluster's members (parameters, `is_sharpe`) and every row of the OOS chunk → `(k, whole, members)`. Inside: the usable models of the whole OOS chunk give the Sharpe bounds (`sharpe_bounds`). The members are joined with them on the parameters, so a member with too few OOS round trips drops out. Points are made from the parameters + OOS net Sharpe, then `find_clusters`. If no sub-cluster of `min_cluster_size` is left, all members get sub 0 and `whole` is True (only if they number at least `min_cluster_size`; otherwise all get -1). The members come back with `oos_sharpe` and `sub` |
| `judge_subclusters(members, max_drop)` | → one row per sub-cluster (sub ≥ 0): `sub`, `size`, `median_is`, `median_oos`, `drop` = (median_is − median_oos) / abs(median_is), `won` = median_oos > 0 and drop < max_drop |
| `oos_round(is_members, oos_rows, ranges, min_round_trips, rolling)` | One round's IS members → `(members, clusters)` for every chosen cluster of the round, with a `parent` column (the IS cluster). `clusters` also has `k` and `whole`. Both are empty, with their columns, if the round has no chosen cluster |

- [x] `max_drop` is now a share: `setting.yaml` gets the comment shown in Step 19, and `test_config.py` checks `0 < max_drop < 1`. **Commit** both with this plan before `rolling_oos` runs
- [x] `judge_subclusters` with 3 models per sub-cluster and `max_drop` 0.5:

  | Sub | IS Sharpes | OOS Sharpes | Median IS | Median OOS | Drop | `won` |
  |---|---|---|---|---|---|---|
  | 0 | 1.3, 1.5, 1.6 | 1.2, 1.3, 1.5 | 1.5 | 1.3 | 0.2 / 1.5 = 0.13 | True |
  | 1 | 1.2, 1.3, 1.4 | 0.1, 0.2, 0.4 | 1.3 | 0.2 | 1.1 / 1.3 = 0.85 | False |
  | 2 | 0.7, 0.8, 0.9 | 1.4, 1.5, 1.6 | 0.8 | 1.5 | -0.7 / 0.8 = -0.88 | True |
  | 3 | 0.2, 0.3, 0.4 | -0.2, -0.1, 0.0 | 0.3 | -0.1 | 0.4 / 0.3 = 1.33 | False |

  Members with sub -1 are ignored
- [x] `judge_subclusters`, the drop is a share of the median IS: 1.5 → 0.8 wins (47%), 1.5 → 0.75 loses (exactly half is out), 0.6 → 0.2 loses (only 0.4 lower, but 67%), -0.2 → 0.5 wins (it rose), -0.4 → -0.1 loses (it rose, but OOS is still ≤ 0)
- [x] `split_on_oos`, with `k_range` [2, 2] where the test is about the split:
  - 300 members (`fast` 10-24 × `slow` 100-119): 160 with OOS Sharpe near 1.0 and 140 near -1.0 → 2 sub-clusters of 160 and 140, `whole` False
  - 150 members in one tight blob → any split leaves pieces below 100, so all 150 get sub 0 and `whole` is True
  - 80 usable members → every sub is -1
  - A member with fewer OOS round trips than `min_round_trips` is not in the result
- [x] `oos_round`: a round with two chosen clusters gives members and sub-clusters of both, each with its `parent`. A round with none gives two empty tables, with their columns
- [x] Stage `rolling_oos`, `run(cfg)`: for each walk-forward, load the sweep table and `members/is_<walk>`. For each round, call `oos_round` with that round's IS members and the rows with `chunk == round["oos"]`, and add `round`. Save `members/oos_<walk>.csv` and `oos_clusters_<walk>.csv`. Print the winning clusters per round. In `main.py`, not in `all`

### Step 23: The live portfolio, chosen on OOS (`pairs.py`, `portfolio.py`, `stages/rolling_pairs.py`)

Goal of the file: *choose the live portfolio from OOS: in each winning cluster, the model with the highest OOS Sharpe and its least correlated partner, weighted by inverse volatility, with equal money per winning cluster.*

| Function | Input → output |
|---|---|
| `portfolio.daily_net_returns(strategy, prices, start, end, cost_rate)` | → `daily_returns(run_on_chunk(...)["equity_net"])`. It is defined at the top of a module, so `run_parallel` can send it to other processes |
| `pick_leader(members)` | One winning cluster's members → the index of the one with the highest `oos_sharpe` (a tie goes to the first, as `idxmax` does) |
| `pick_partner(returns, leader)` | OOS daily net returns, one column per candidate → the column (not the leader's) with the lowest correlation with the leader's |
| `inverse_vol_weights(returns)` | The leader's and partner's OOS daily net returns → weights ∝ 1 / std, summing to 1 |
| `make_portfolio(members, clusters, prices, start, end, model_class, params, cost_rate, n_jobs)` | One round's OOS files and the OOS chunk's dates → one row per model of the portfolio: `parent`, `sub`, `role` (leader or partner), the parameters, `oos_sharpe`, `oos_vol` (std of daily net returns), `corr` (with the leader; 1 for the leader), `weight`. For each winning cluster: leader (`pick_leader`) → candidates (the other members with `oos_sharpe` > 0) → the leader and all candidates rerun on OOS in one `run_parallel` call → partner → pair weights ÷ number of winning clusters. Empty, with its columns, if no cluster won |

- [x] `pick_leader`: members with `oos_sharpe` 0.8, 1.9, -0.2, 1.4 → the second (1.9). With 1.9 twice, the first of the two
- [x] `pick_partner`: leader returns [1, 2, 3, 4]; candidates C1 = [2, 4, 6, 8] (correlation 1), C2 = [4, 3, 2, 1] (correlation -1), C3 = [1, 3, 2, 4] (correlation 4 / 5 = 0.8) → C2
- [x] `inverse_vol_weights`: leader [0.02, -0.02, 0.02, -0.02] and partner [0.01, -0.01, 0.01, -0.01]. The leader's std is twice the partner's, so the weights are 1/3 and 2/3
- [x] `daily_net_returns` equals `daily_returns` of `run_on_chunk` on the same chunk
- [x] `make_portfolio` on made-up prices, with OOS tables written by hand (two winning clusters, one losing): 4 rows, a leader and a partner from each winning cluster and none from the losing one, each leader has its cluster's highest `oos_sharpe`, the weights add up to 1, and in each pair they are ∝ 1 / `oos_vol`. A round with no winner gives an empty table with its columns
- [x] Test (no lookahead): changing prices after the OOS chunk changes nothing in `make_portfolio`'s result
- [x] Stage `rolling_pairs`, `run(cfg)`: for each timeframe, load prices, then make chunks and rounds as `rolling_sweep` does. Stop with an error if the OOS files have a round that these chunks don't (rerun the stages from `rolling_is`). For each strategy and round, call `make_portfolio` with the OOS chunk's dates, `STRATEGIES[name]`, `list(cfg["sweep"][name])` and `cfg["sweep"]["n_jobs"]`, and add `round`. Save `portfolio_<walk>.csv`. In `main.py`, not in `all`
- [x] Time one round first. A winning cluster can have 1,000 candidates, and a round can have 10 or more winning clusters
- [x] Write in the log, per walk-forward: the rounds with a portfolio and the models per portfolio. Then **commit** `is_clusters_*`, `oos_clusters_*` and `portfolio_*` before the live run. The commit time proves the choices came first

### Step 24: Charts of the choices (`plotting/clusters.py`, `plotting/rounds.py`, `stages/rolling_plot.py`)

Goals: `plotting/clusters.py` draws *one round's clusters on the parameter plane*; `plotting/rounds.py` draws *one point per round*.

| Function | Draws |
|---|---|
| `clusters.map_panels(members, name)` | Which panels to draw: SMA one panel (`slow` against `fast`); RSI one panel for each of 4 `period` values spread over those present (`buy_below` against `sell_above`) |
| `clusters.plot_is_map(ax, members, x, y)` | Every usable IS model coloured by cluster, -1 in grey, the chosen clusters outlined |
| `clusters.plot_oos_map(ax, members, portfolio, x, y)` | The chosen clusters' models coloured by sub-cluster, the winning ones outlined, the leader and partner as stars |
| `rounds.plot_counts(ax, is_clusters, oos_clusters, n_rounds)` | Per round: the number of chosen clusters and of winning clusters. 0 = cash |
| `rounds.plot_medians(ax, oos_clusters, max_drop)` | Each sub-cluster as a point (median IS, median OOS), with the lines OOS = 0 and OOS = (1 − `max_drop`) × IS, which is half of IS. Filled = won |
| `rounds.plot_portfolio_params(axes, portfolio, ranges, n_rounds)` | One panel per parameter: the leaders and partners of each round. This shows whether the area moves, which is my mentor's claim |

- [x] Test `map_panels`: RSI models with periods 2 to 9 give 4 panels, for periods 2, 4, 7 and 9. The other charts are checked by eye
- [x] Stage `rolling_plot`: for each walk-forward, save `clusters_<walk>_round<r>.png` for the first and last round (IS map on top, OOS map below), plus `rounds_<walk>.png`, `medians_<walk>.png` and `portfolio_params_<walk>.png`. Skip the last two if the walk-forward never had a portfolio. In `main.py`, not in `all`

### Step 25: Trade the live chunks (`portfolio.py`, `live.py`, `compare.py`, `stages/rolling_live.py`)

Nothing is chosen here: every decision is read from `portfolio_<walk>.csv`.

| File | Function | Input → output |
|---|---|---|
| `portfolio.py` | `combine(results, weights)` | gains an `entries` column: the number of models that buy on each bar |
| `portfolio.py` | `trade_portfolio(rows, model_class, params, prices, start, end, cost_rate)` | One round's portfolio rows → the portfolio's result on that chunk: each model `run_on_chunk`, then `combine` with `rows["weight"]` |
| `live.py` | `cash(index)` | exists: no position, no return, equity 1 |
| `live.py` | `live_round(rows, round_, chunks, prices, model_class, params, cost_rate)` | → (the part to join, one row). A portfolio → `trade_portfolio` on the live chunk, and on the OOS chunk for the row. No portfolio → `cash`. Row: `round`, `live_start`, `live_end`, `n_models`, `oos_sharpe`, `live_sharpe`, `round_trips` (NaN Sharpes and 0 for cash) |
| `live.py` | `restart_equity(result)`, `join_live(parts)` | Equity again from the bar returns, starting at 1. The live chunks in order become one equity curve |
| `compare.py` | `buy_and_hold(prices, start, end, cost_rate)` | Buy & Hold over the whole live span, with the same costs |
| `compare.py` | `cut_dates(result, start, end)` | `restart_equity(result.loc[start:end])` |
| `compare.py` | `summarize_portfolio(result)` | `summarize`, with `round_trips` = `entries.sum()` and `buys_sells` dropped: a portfolio's turnover is a share of the money, not a count of trades |
| `compare.py` | `compare_rows(walk, live, benchmark, spans)` | For each span (the whole live span, and `compare`), one row for the portfolio and one for Buy & Hold, both cut to the same dates |
| `save.py` | `save_equity(result, name)`, `load_equity(name)` | Daily equity (the last bar of each day) in `reports/rolling/equity/` |

`oos_sharpe` in the row is for the analysis only. It is not a fair estimate of live: the leader, partner and weights were chosen on OOS.

- [x] `combine`: two models at weight 0.5 that each buy once, on different bars → `entries` adds up to 2. `summarize` on the combined result finds 0 round trips, because the turnover is 0.5, never 1
- [x] `trade_portfolio` equals `combine` of `run_on_chunk` done by hand
- [x] `live_round`: with a portfolio, the part covers exactly the live chunk's bars. With no rows, the part is cash (equity 1 at the end) and the row has NaN and 0 round trips
- [x] `join_live`: a +10% chunk, a cash chunk, then a +10% chunk give equity 1.1, flat at 1.1, then 1.21
- [x] `cut_dates`: equity 1, 1.1, 1.21, 1.331 (three bars of +10%), cut from the third bar, gives 1.1, 1.21
- [x] `compare_rows` gives 4 rows per walk-forward, and Buy & Hold's row equals `summarize(buy_and_hold(...))` on the same span
- [x] Stage `rolling_live`, `run(cfg)`, for each timeframe: prices, chunks, rounds. The live span runs from the first bar of round 1's live chunk to the last bar. Save `buy_and_hold` with `save_equity` as `buy_and_hold_<tf>`. For each strategy: `live_round` for each round, then `join_live`. Save `live_<walk>.csv` and `equity/<walk>.csv`, and print the rounds traded and the live net Sharpe. After the last timeframe, save all the `compare_rows` as `live_summary.csv`. In `main.py`, not in `all`
- [x] **Real run, once**, on all 6 walk-forwards, like the test run of Case 1
- [ ] Check: Buy & Hold on 2023-2024 is close to Case 1's net Sharpe of 2.02. It is the same market; only the timeframe and one entry cost differ
- [x] Write the live result in the log, then **commit** it with the files in `reports/rolling/`

### Step 26: Live charts, results and analysis (`plotting/live.py`, `stages/rolling_live_plot.py`)

| Function | Draws |
|---|---|
| `mark_rounds(ax, rounds)` | A dashed line at the start of each live chunk, and the cash rounds shaded grey. `rounds` is `live_<walk>.csv`; turn its dates into timestamps with `pd.to_datetime` first |
| `plot_round_sharpes(ax, rounds)` | Per round: the portfolio's OOS net Sharpe and its live net Sharpe |

- [ ] Stage `rolling_live_plot`, for each walk-forward: `live_<walk>.png` (live equity against Buy & Hold with the drawdown below, using `plot_equity` and `plot_drawdown`, then `mark_rounds`) and `live_decay_<walk>.png` (`plot_round_sharpes`). In `main.py`, not in `all`
- [x] Fill in this table. Live from, Rounds and Rounds traded come from `live_<walk>.csv`; the rest from `live_summary.csv`

| Strategy | Timeframe | Live from | Rounds | Rounds traded | Net Sharpe, live | Buy & Hold, same dates | Net Sharpe, 2023-2024 | Cum. return, net | Max DD, net | Round trips |
|---|---|---|---|---|---|---|---|---|---|---|
| SMA | `15m` | 2019-04-19 | 20 | 5 | -0.52 | 1.10 | -0.29 | -54.9% | -61.1% | 5,168 |
| SMA | `30m` | 2019-11-14 | 9 | 6 | 0.94 | 1.04 | 1.34 | 312.1% | -48.1% | 6,845 |
| SMA | `1h` | 2021-07-31 | 3 | 1 | -0.87 | 0.70 | cash | -52.6% | -60.3% | 4,107 |
| RSI | `15m` | 2019-04-19 | 20 | 11 | 0.57 | 1.10 | 0.79 | 103.3% | -45.7% | 1,934 |
| RSI | `30m` | 2019-11-14 | 9 | 5 | 0.74 | 1.04 | 1.02 | 150.4% | -48.5% | 1,140 |
| RSI | `1h` | 2021-07-31 | 3 | 1 | -0.53 | 0.70 | cash | -55.9% | -67.3% | 103 |

Case 1 on 2023-2024, for comparison: SMA chosen 1.70, RSI chosen 1.81, Buy & Hold 2.02 (net Sharpe).

- [ ] The analysis answers these questions. It only reads files: nothing in it changes a rule. Where to look is in brackets
  - Does the rolling update beat Buy & Hold on the same dates? Does it beat Case 1 on 2023-2024? (the table, `live_<walk>.png`)
  - How often is a round in cash, and which phase sends it there: no k, no cluster with median > 0, or no winner? (`is_clusters_`, `oos_clusters_`, `rounds_<walk>.png`)
  - Are the clusters real areas of the matrix, or slices of the grid? (`clusters_<walk>_round<r>.png`)
  - Prediction strength doesn't fall steadily with k. On chunk 1 of SMA `15m`, k = 7 to 11 fail but k = 12 passes. Does the chosen k jump between rounds? (k in `is_clusters_`)
  - How do the sub-clusters' medians move from IS to OOS? How many win because OOS was better? (`medians_<walk>.png`)
  - How much does the portfolio's Sharpe fall from OOS to live? That fall is the overfitting bias of the choice, measured directly (`live_decay_<walk>.png`)
  - Are leader and partner really different? How low is the partner's correlation inside one area? How far does each one's Sharpe fall from OOS to live? (`corr` and `oos_sharpe` in `portfolio_`; each model's Sharpe on the live chunk is in `sweeps/`)
  - Does the chosen area move from round to round, or jump around at random? (`portfolio_params_<walk>.png`)
  - How many models does a live portfolio hold, and what do the switches cost? (`n_models`, `round_trips`, and `cum_gross` against `cum_net` in `live_summary.csv`)
  - Many short chunks (`15m`) or few long ones (`1h`): which works better, and is it the chunk length or the timeframe?

### Step 27: Write-up and hand-in of Case 2

- [ ] `notebooks/03_rolling.ipynb`: the idea and the chunk diagram, the rules, the choices per round, the live equity, the results table, analysis and limitations. It imports from `src/` and reads `reports/rolling/`, and reruns no stage. *Restart Kernel and Run All* works
- [ ] README: the seven Case 2 stages in order, the structure, and the results table
- [ ] `reports/report.tex`: the Case 2 method and result
- [ ] Every number in the README, report, notebook and log matches `reports/rolling/`
- [ ] Every file follows the two rules of section 5: no function in a stage, and a one-line goal at the top of every file
- [ ] `pytest` passes, the log is up to date, and `local` is merged into `main` through a pull request

## 7. Timeline

| Day | Date | Steps | Status |
|---|---|---|---|
| 1-6 | Wed 16 - Tue 22 Dec | 1-12: data, strategies, engine, metrics, charts, search, **final result of Case 1** | Done |
| 7-8 | Wed 23 - Thu 24 Dec | 14-18: many cores, Case 1 code removed, chunks, rolling sweep. A first Case 2 method, now replaced | Done. Full sweep run on 25 Dec |
| 9 | Fri 25 Dec | This plan. 19: remove the old method, commit the rules. 20: `clustering.py` | |
| 10 | Sat 26 Dec | 21: IS, 22: OOS | End of Phase 1 |
| After | Mon 28 Dec on | 23: live portfolio, 24: charts, 25: live run, 26: analysis, 27: write-up. 13: Case 1 wrap-up | Depends on my mentor's answer to question 1 in section 8 |

If my mentor wants Phase 1 handed in on 26 Dec, Step 13 comes before any Case 2 step. In Case 2, cut `15m` first (it is the slowest), never the costs, the OOS phase or the tests. Decide any cut before running, not after seeing results.

## 8. Topics to learn and questions for my mentor

### Topics to learn

| Topic | In short | Where it is used |
|---|---|---|
| Overfitting bias | The best of many models looks better than it really is | The reason for everything below |
| IS / OOS / walk-forward | Choose on one part of the data, judge on another, and repeat the split as time moves on | Case 2 |
| k-means clustering | Put k centres, give each point to its nearest centre, move each centre to the average of its points, repeat until nothing changes | Steps 20-22 |
| Prediction strength | Choose k without labels: cluster two random halves; if the clusters are real, the halves agree on which points belong together | Steps 20-22 |
| Scaling by percentiles | Scale by the 5th and 95th percentile and clip, so a few extreme values don't set the scale | Step 20 |
| Median against mean | The median isn't moved by a few extreme values | Steps 21-22 |
| Correlation | How much two return series move together, from -1 to 1. Low correlation = more diversification | Step 23 |
| Inverse-volatility weights | Money ∝ 1 / volatility, so each model brings about the same risk | Step 23 |
| Alpha decay | An edge that gets weaker over time. It shows as a lower Sharpe out of sample | Step 22 |
| Monte Carlo simulation, market regimes | Resampling to see what luck alone can produce; splitting results by rising, falling and sideways markets | After Case 2 |

### Questions for my mentor

1. Is Case 2 expected by 26 Dec, or can it come after Phase 1?
2. Do my defaults (marked * in section 4.4) match what you meant? Especially:
   - The partner comes from the same winning cluster and must have made money on OOS
   - Weights: inverse volatility inside a pair, equal money per winning cluster
   - Net Sharpe is scaled by the 5th and 95th percentile of the chunk, not by its min and max
3. Should the Sharpe count more in k-means? It is 1 column of 3 for SMA, but 1 of 4 for RSI.

## 9. Questions my mentor may ask

Both cases:
1. Where could lookahead enter this project, and how do you prove it doesn't?
2. Why multiply by √365 and not √252? Why daily returns even for 15-minute bars?
3. Why is the cost charged on the change in position, not on the position?
4. What does a Sharpe of 0.9 mean? What does it hide?
5. Why can RSI stay below 30 while the price keeps falling?
6. Which strategy follows the trend, and which bets on mean reversion?
7. Which of your assumptions is least realistic?
8. You tested hundreds of thousands of models. How do you know the chosen ones aren't just lucky?
9. Why does the engine do the shift, and not the strategies?
10. Why are there gaps in the data, and why fill them with the last close?
11. What is survivorship bias, and does it affect this project? (Bitcoin is itself a survivor)

Case 2:

12. Why does only the live chunk count, and not the OOS chunk?
13. Why must each round be independent of the rounds before it?
14. Why can't you report only the best of the 6 walk-forwards?
15. How does k-means work, and why scale the parameters and the Sharpe before it?
16. Why scale the Sharpe by the 5th and 95th percentile and not by min and max?
17. How do you choose k? Why not the k with the lowest error? (The error always falls as k grows)
18. Why at least 100 models in a cluster?
19. Why the median, not the mean?
20. Why cluster again on OOS instead of judging the whole chosen cluster?
21. Why compare a sub-cluster's OOS median with its own IS median, not its parent's?
22. A sub-cluster did better on OOS than on IS. Why keep it?
23. I said: choose the most stable area, not the best metric. Why is the leader the best model on OOS? Will its live Sharpe be as high?
24. Why pick the partner by lowest correlation? What if the correlation is negative?
25. Why inverse volatility?
26. How many models can a live portfolio hold, and what do the switches cost?
27. Why is the portfolio's OOS Sharpe not a fair estimate of its live Sharpe?
28. If the chosen areas jump around from round to round, what does that tell you about the strategy?

## 10. Daily log template

```
## YYYY-MM-DD (Day N)
Done:
Difficulties:
Questions:
Next:
```

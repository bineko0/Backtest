# Phase 1 Plan: RSI and SMA Backtest

Covers the three required exercises and the end-of-week-2 deliverables. The math topics (OLS, MSE gradient) are separate.

Dates assume Day 1 is Wed 16 Dec 2026 and there are 10 working days, ending Tue 29 Dec.

## 1. What "done" means

| Required exercise | Finished when |
|---|---|
| 1. Two strategies | RSI and SMA Crossover each turn prices into a signal, and tests pass |
| 2. Backtest engine | One engine runs both strategies and returns trades, PnL, a summary and a plot |
| 3. Performance analysis | Each notebook compares the strategy with Buy & Hold: cumulative return, Sharpe and max drawdown, gross and net |

Also due: a before/after lookahead example, a documented repo, and daily logs.

## 2. Decisions to confirm

Start with the defaults. Don't wait for answers.

| Decision | Default | Why |
|---|---|---|
| Asset and period | BTC-USD, daily, 2015-01-01 to 2024-12-31 | Longest crypto history, covering several booms and crashes |
| Data source | Yahoo Finance through `yfinance` | Free, no account, already in the requirements |
| Day boundary | Daily bars close at 00:00 UTC | Crypto trades 24/7, so the "close" is only a convention |
| Direction | Long or flat (position 1 or 0) | "Sell" closes the position. No short selling |
| RSI | 14 days, Wilder smoothing, buy < 30, sell > 70 | Standard version |
| SMA | 20 and 50 days | Standard version |
| Costs | 15 bps per side: fee 10, half-spread 1, slippage 4 | An assumption, so keep it adjustable. Use your exchange's real fee if you have one |
| Execution | Position = `signal.shift(1)`, filled at the open of t+1 | The signal is only known after the close of t, so the next open is the first price you can trade at |
| Sharpe | Daily returns, risk-free rate 0, × √365 | Crypto trades every day. Stocks use √252 |

**Updated** `shift(1)` fill with open of t+1.

Choose the parameters now and don't change them after seeing results. Tuning on the same data you report is overfitting.

## 3. Structure and workflow

```
src/
  data_loader.py   download, cache, clean
  strategies.py    Strategy base class, SMACrossover, RSIStrategy, BuyAndHold
  costs.py         CostModel (fee, half-spread, slippage)
  engine.py        signal -> position -> PnL -> trades
  metrics.py       cumulative return, Sharpe, drawdown
  plotting.py      equity and drawdown charts
tests/             one test file per module
notebooks/         01_sma.ipynb, 02_rsi.ipynb
reports/           saved charts
logs/LOG.md        daily log
```

```
prices -> Strategy -> signal (decided at close t)
       -> Engine   -> position = signal.shift(1)
                   -> gross return = overnight return x yesterday's position,
                                   compounded with intraday return x today's position
                   -> net return = gross return - turnover x cost
       -> Metrics  -> summary, trades, plot
```

**Only the engine shifts.** Strategies return the unshifted signal. If both shift, trades are a day late; if neither does, you have lookahead.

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
| 2 | Thu 17 Dec | Data loader | A: data |
| 3 | Fri 18 Dec | SMA signal | |
| 4 | Mon 21 Dec | RSI signal | B: signals |
| 5 | Tue 22 Dec | Engine: position, PnL, costs | C: engine |
| 6 | Wed 23 Dec | Trades list, metrics | |
| 7 | Thu 24 Dec | Plots, full run, lookahead demo | D: results |
| 8 | Fri 25 Dec | SMA notebook | |
| 9 | Mon 28 Dec | RSI notebook, README | E: reports |
| 10 | Tue 29 Dec | Review, buffer, mentor walkthrough | F: hand-in |

If fall behind, cut optional charts and extras first. Never cut the shift, the costs or the tests.

## 5. Step by step

### Day 1: Setup
- [x] Activate the environment: `.venv\Scripts\Activate.ps1`
- [x] Create `tests/`, `logs/LOG.md` and the empty modules in `src/`
- [x] Add `pytest.ini` with `[pytest]` and, on the next line, `pythonpath = src`
- [x] Send the section 2 decisions to your mentor

### Day 2: Data loader
- [x] Download with `yfinance`. Pass `multi_level_index=False` to get plain column names
- [x] The `end` date is excluded, so use `2025-01-01` to include 31 Dec 2024
- [x] Cache to `data/`. It is ignored by Git, so the loader must be able to download again
- [x] Check that dates are sorted, unique and in UTC, and that prices are positive. Yahoo returns daily dates without a timezone, so label them as UTC
- [x] Check that no calendar day is missing. Crypto has no weekends or holidays, so any gap is a data problem
- [x] Keep the end date fixed. Today's bar is still changing until 00:00 UTC
- [x] Report missing values. Never use `bfill`, because it copies future prices into the past

**Checkpoint A**
- [x] You get 3,653 rows, one per calendar day, with no missing values
- [x] You can explain survivorship bias. Bitcoin is itself a survivor: we test it because it succeeded, while many other coins went to zero
- [x] You can explain corporate actions (stock splits, dividends) and why they don't affect Bitcoin. Crypto's equivalents are forks, token swaps and delistings

### Days 3-4: Strategies
- [ ] Base class `Strategy` with `generate_signals(prices)`, returning 0 or 1 for each date
- [ ] `BuyAndHold`: always 1
- [ ] `SMACrossover`: 1 when SMA20 > SMA50, otherwise 0. The first 49 days are 0
- [ ] `RSIStrategy`: average gains and losses with `ewm(alpha=1/14, adjust=False, min_periods=14)`
- [ ] RSI must remember its state: 1 below 30, 0 above 70, and the previous value in between (`ffill`)

A common RSI mistake is holding only on days when RSI < 30. The rule is to buy below 30 and **keep holding** until RSI goes above 70.

**Checkpoint B**
- [ ] RSI stays between 0 and 100, and signals contain only 0 and 1
- [ ] **No-lookahead test:** signals from the first 500 rows equal the first 500 signals from the full data
- [ ] On a price chart with buy and sell markers, the signals look right

### Day 5: Engine core
- [ ] `position = signal.shift(1)`, with the first value 0
- [ ] Gross return with fills at the open:

  ```python
  prev_position = position.shift(1).fillna(0)
  overnight = (open_ / close.shift(1) - 1).fillna(0)   # previous close -> today's open
  intraday  = close / open_ - 1                        # today's open -> today's close
  gross = (1 + prev_position * overnight) * (1 + position * intraday) - 1
  ```

  Trades happen at the open, so yesterday's position earns the overnight move and today's position earns the rest of the day.
- [ ] `turnover = abs(position change)`. Count the first entry as a trade
- [ ] `net = gross - turnover * cost_rate`, where 15 bps = 0.0015
- [ ] `equity = (1 + returns).cumprod()`

Make this your first engine test, using a cost of 10 bps per side:

| Day | Open | Close | Signal | Position | Gross | Net |
|---|---|---|---|---|---|---|
| 1 | 100 | 100 | 0 | 0 | 0% | 0% |
| 2 | 100 | 105 | 1 | 0 | 0% | 0% |
| 3 | 100 | 110 | 1 | 1 | +10% | +9.9% |
| 4 | 110 | 99 | 0 | 1 | -10% | -10% |
| 5 | 108.9 | 100 | 0 | 0 | +10% | +9.9% |

Total: **+8.90% gross, +8.70% net**. You buy at the day 3 open (100) and sell at the day 5 open (108.9). Day 5 has position 0 but still earns +10%, because you hold overnight and sell at the open. Without the shift, gross becomes **+10%**. That difference is lookahead bias.

**Checkpoint C (the most important one)**
- [ ] The table above passes as a test
- [ ] With zero cost, net equals gross
- [ ] Changing a future price does not change any earlier result
- [ ] You can explain why the shift exists and why it is in the engine

### Day 6: Trades and metrics
- [ ] Trades list: entry date and price, exit date and price, gross and net return, days held. Entry and exit prices are **open** prices
- [ ] Mark a trade still open on the last day as open. Don't drop it
- [ ] Cumulative return: `equity.iloc[-1] - 1`
- [ ] Sharpe: `mean / std * sqrt(365)`. Return NaN if the standard deviation is 0
- [ ] Max drawdown: the lowest value of `equity / running peak - 1`, with the peak starting at 1
- [ ] Test each metric on a small example worked out by hand

### Day 7: Plots, full run, lookahead demo
- [ ] Plot equity (strategy gross, strategy net, Buy & Hold) with drawdown below it. Use a log scale for equity, or the early years look flat
- [ ] Run SMA, RSI and Buy & Hold through the same engine with the same dates and costs
- [ ] Compare shift 0 (wrong) with shift 1 (correct)

**Use SMA for the lookahead demo.** RSI buys just after a fall, so without the shift it also takes that day's loss. On this data lookahead turns RSI from a large gain into a loss. It is still a bug, and it makes a good point for your RSI notebook.

**Checkpoint D:** compare with these reference values, from a separate quick calculation using the section 2 defaults.

| Run | Cum. return gross | Cum. return net | Sharpe gross | Sharpe net | Max DD net | Buys + sells |
|---|---|---|---|---|---|---|
| Buy & Hold | 29,647% | 29,603% | 1.17 | 1.17 | -83.4% | 1 |
| SMA, shift 1 | 17,607% | 15,726% | 1.26 | 1.23 | -72.4% | 75 |
| SMA, shift 0 (wrong) | 27,829% | 24,867% | 1.35 | 1.32 | -68.6% | 75 |
| RSI, shift 1 | 1,140% | 1,076% | 0.81 | 0.79 | -64.6% | 36 |
| RSI, shift 0 (wrong) | -22% | -27% | 0.17 | 0.16 | -86.0% | 36 |

Small differences are fine because Yahoo can revise its data. For a large one, check the shift, the RSI smoothing, the first-entry cost and the dates, in that order. Don't adjust the code just to match.

The returns are huge because Bitcoin rose about 300 times in this period. That says little about the strategies, so always compare with Buy & Hold. Both strategies earn less than Buy & Hold. SMA has a slightly higher Sharpe, and both have smaller drawdowns, though still very large. Report that as it is.

### Days 8-9: Notebooks and README
Import from `src/` in the notebooks and don't copy engine code into them. Use the same outline in both:

1. The idea, the rule and the parameters
2. Data and assumptions, including costs
3. Signals on a price chart
4. Results table (gross, net, Buy & Hold) and equity/drawdown plot
5. Lookahead: shift 0 against shift 1
6. Analysis: when it works, when it fails, what costs do, and limitations

Questions to answer in the analysis:
- [ ] Why does it earn less than Buy & Hold? Look at the share of days invested (about 57% for SMA, 39% for RSI)
- [ ] Is the drawdown smaller, and is it worth the lost return?
- [ ] Are there enough trades to trust the result? RSI makes only 18 round trips in 10 years
- [ ] What happens to net Sharpe at 30 and 50 bps?
- [ ] Would you expect Bitcoin's 2015-2024 growth to repeat? What does that mean for these results?

README: purpose, structure, setup, how to run, assumptions, results table, limitations.

**Checkpoint E**
- [ ] Both notebooks run from top to bottom with *Restart Kernel and Run All*
- [ ] Every number in the text matches the output

### Day 10: Review and hand-in
**Checkpoint F**
- [ ] A fresh clone works using only the README
- [ ] `pytest` passes
- [ ] No data files or secrets are committed
- [ ] Logs are up to date
- [ ] `local` is merged into `main` on GitHub
- [ ] You can answer the questions below without notes

## 6. Questions your mentor may ask

1. Where could lookahead enter this project, and how do you prove it doesn't?
2. Why multiply by √365 here and not √252? What changes for hourly data?
3. Why is cost charged on the change in position, not on the position?
4. What does a Sharpe of 1.2 mean? What does it hide?
5. Why can RSI be below 30 while the price keeps falling?
6. Which strategy is momentum/trend following, and which is mean reversion?
7. Which of your assumptions is least realistic?

## 7. Daily log template

```
## YYYY-MM-DD (Day N)
Done:
Difficulties:
Questions:
Next:
```

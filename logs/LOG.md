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

I first tried SMA 20/50 on daily data. It gave only 75 signals over 2015-2024, about 7-8 per year, which is too few. To test shorter timeframes, I switched the data source from Yahoo Finance to Binance.

1. **Data loader** ([data_loader.py](../src/data_loader.py)): rebuilt for Binance, with the timeframe as a parameter. Downloaded BTCUSDT 2018-2024 at 15m, 30m, 1h, 4h and 1d.
2. **Strategies** ([strategies.py](../src/strategies.py)): SMA crossover and RSI, both with adjustable parameters. On 1h data, SMA 20/50 now gives about 210 signals per year.
3. **Plot** ([plotting.py](../src/plotting.py)): candlestick chart with buy/sell signals. The SMA chart is done, the RSI chart is mostly done.
4. **Tests** ([tests/](../tests)): 13 tests cover the data loader and SMA. All pass. RSI has no tests yet.
5. **Plan** ([PLAN.md](../PLAN.md)): added a search over 70 SMA models (5 timeframes × 14 SMA pairs), with separate train and test periods.

**Ongoing**
- **RSI:** writing its tests and trying other parameters. It still gives few signals: with the default 14/30/70, about 63 per year on 1h and 3 per year on 1d.

**Next**
- Finish RSI, then start the backtest engine

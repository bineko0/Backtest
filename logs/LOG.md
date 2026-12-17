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
- **SMA by hand:** calculated SMA 2/3 signals on a small sample (8 prices), then used it as a test.
- **Few signals:** SMA 20/50 on daily data gives only 75 signals over 2015-2024, about 7-8 per year.
- **Missing data:** even Bitcoin has missing hours (received 61,248 of 61,368 hourly bars, 2018-2024). I fill them with `ffill`, which only uses past prices, to avoid lookahead bias.
- **Survivorship bias:** testing only Bitcoin, a coin that survived, can make the results look slightly better. The effect is smaller here because the project was only about Bitcoin from the start.
- **Corporate actions:** stock splits and dividends do not affect Bitcoin.

**Done**
1. **Data loader** ([data_loader.py](../src/data_loader.py)): rebuilt with Binance data instead of Yahoo Finance, so the timeframe is easy to change. Rewrote its tests to match.
2. **Strategies** ([strategies.py](../src/strategies.py)): modular SMA model, with the two SMA lengths as parameters.
3. **Plot** ([plotting.py](../src/plotting.py)): candlestick chart with the SMA lines and buy/sell signals.

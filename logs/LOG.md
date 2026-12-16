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
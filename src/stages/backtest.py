"""Stage: run one strategy through the engine and compare with benchmark"""
from costs import CostModel
from data_loader import load_prices
from engine import extract_trades, run_backtest
from metrics import summarize
from save import save_to_csv, save_summary
from strategies import make_strategy, BuyAndHold


def run(cfg):
    #1: Load price
    prices = load_prices(**cfg["data"])

    #2: Signal                                                 
    strategy = make_strategy(cfg)
    signal = strategy.generate_signals(prices)

    #3: Cut to the run period, then derive trade list
    period = cfg["run_period"]
    start, end = cfg["periods"][period]
    prices = prices.loc[start:end]
    signal = signal.loc[start:end]

    shift = cfg["engine"]["shift"]
    cost_rate = CostModel(**cfg["costs"]).rate
    result = run_backtest(prices, signal, cost_rate, shift)
    trades = extract_trades(prices, result)
    name = save_to_csv(result, trades, strategy, cfg, shift)
    
    #4: Benchmark buy&hold
    bh_signal = BuyAndHold().generate_signals(prices)
    benchmark = run_backtest(prices, bh_signal, cost_rate, shift=1)
    bh_trades = extract_trades(prices, benchmark)
    bh_name = save_to_csv(benchmark, bh_trades, BuyAndHold(), cfg)

    #5: Summary
    rows = []
    for label, res, trd in [(name, result, trades), (bh_name, benchmark, bh_trades)]:
        row = summarize(res)
        print(f"{label}: {len(res)} bars, {len(trd)} trades | "
              f"cum gross {row['cum_gross']:.1%}, net {row['cum_net']:.1%} | "
              f"Sharpe gross {row['sharpe_gross']:.2f}, net {row['sharpe_net']:.2f} | "
              f"max DD net {row['max_dd_net']:.1%} | buys+sells {row['buys_sells']}")
        rows.append({"run": label, "bars": len(res), "trades": len(trd), **row})
    print("Saved", save_summary(rows, name))
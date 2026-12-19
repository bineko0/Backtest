"""Stage: run one strategy through the engine and save the result and trades"""
from costs import CostModel
from data_loader import load_prices
from engine import extract_trades, run_backtest, save_to_csv
from strategies import make_strategy


def run(cfg):
    #1: Load price
    prices = load_prices(**cfg["data"])
    data_frequency = cfg["data"]["data_frequency"]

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
    
    #5: Create name, then save to csv
    params = [str(v) for v in vars(strategy).values()]     # RSI -> ["14", "30", "70"], BuyAndHold -> []
    parts = [type(strategy).__name__, *params, data_frequency, period]
    if shift != 1:
        parts.append(f"shift{shift}") 
    name = "_".join(parts)

    for path in save_to_csv(result, trades, name):
        print("Saved", path)
    print(f"Bars: {len(result)}, trades: {len(trades)}, "
          f"gross: {result['equity_gross'].iloc[-1] - 1:.1%}, "
          f"net: {result['equity_net'].iloc[-1] - 1:.1%}")
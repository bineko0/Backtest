"""Stage: final result, Case 1: rerun each chosen model of cfg["final"] on train and test, save to reports/final/"""
import matplotlib.pyplot as plt

from costs import CostModel
from data_loader import load_prices
from engine import extract_trades, run_backtest
from metrics import summarize
from plotting.equity import plot_drawdown, plot_equity
from plotting.signals import add_rsi_panel, add_signals, add_sma_lines
from plotting.style import apply_style
from save import save_final_csv, save_final_figure
from strategies import STRATEGIES, BuyAndHold

DEFAULTS = {"sma": "SMA, default", "rsi": "RSI, default", "buy_and_hold": "Buy & Hold"}     # kind -> label in the test table


def file_name(kind, params, data_frequency):
    """e.g. sma_14_190_4h"""
    return "_".join([kind, *(str(v) for v in params.values()), data_frequency])


def backtest_period(prices, signal, start, end, cost_rate):
    """Cut prices and signal to one period, run the engine, list the trades"""
    prices = prices.loc[start:end]
    result = run_backtest(prices, signal.loc[start:end], cost_rate)
    return result, extract_trades(prices, result)


def plot_signals(prices, signal, strategy, kind, start, end, title):
    """Close price of one period with buy/sell markers, plus the SMA lines or the RSI panel"""
    period = slice(start, end)                                  # .loc[period] is .loc[start:end]
    shown = prices.loc[period]

    fig, ax = plt.subplots()
    ax.set(title=title, ylabel="Price (USDT)")
    ax.plot(shown["Close"], color="grey", linewidth=0.8, label="Close")     # a line: years of candles would be unreadable

    if kind == "sma":
        add_sma_lines(ax, prices, strategy, period)
    else:
        add_rsi_panel(fig, ax, prices, strategy, period)

    add_signals(ax, shown, signal.loc[period])                  # last on ax: its legend() lists every line
    fig.supxlabel("Time (UTC)")
    return fig


def run(cfg):
    #1: Set up
    apply_style()
    cost_rate = CostModel(**cfg["costs"]).rate
    test_start, test_end = cfg["periods"]["test"]
    chosen_rows = []                                            # chosen rows of the test table

    for model in cfg["final"]:
        #2: The chosen model
        params = dict(model)
        label = params.pop("label")
        kind = params.pop("strategy")                           # "sma" or "rsi", also the subfolder
        data_frequency = params.pop("data_frequency")

        chosen = STRATEGIES[kind](**params)
        name = file_name(kind, params, data_frequency)

        #3: Signals on the full history (warm-up included), cut later
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})
        signal = chosen.generate_signals(prices)
        bh_signal = BuyAndHold().generate_signals(prices)

        #4: Summary, trades, equity and signal chart on each period
        for period, (start, end) in cfg["periods"].items():    # ("train", [start, end]), then ("test", ...)
            result, trades = backtest_period(prices, signal, start, end, cost_rate)
            benchmark, _ = backtest_period(prices, bh_signal, start, end, cost_rate)
            file = f"{name}_{period}"

            rows = [{"model": label, **summarize(result)},
                    {"model": "Buy & Hold", **summarize(benchmark)}]
            save_final_csv(rows, f"{file}_summary", kind)
            save_final_csv(trades, f"{file}_trades", kind)

            fig, (ax_eq, ax_dd) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
            ax_eq.set_title(f"{label} ({data_frequency}), {start} to {end}: equity")
            plot_equity(ax_eq, result, benchmark)
            plot_drawdown(ax_dd, result, benchmark)
            fig.supxlabel("Time (UTC)")
            save_final_figure(fig, cfg, f"{file}_equity", kind)

            fig = plot_signals(prices, signal, chosen, kind, start, end,
                               f"{label} ({data_frequency}), {start} to {end}: signals")
            save_final_figure(fig, cfg, f"{file}_signals", kind)

            if period == "test":
                chosen_rows.append({"model": label, "name": name, **summarize(result)})

    #5: Default SMA, default RSI and Buy & Hold on test, all at cfg["data"]["data_frequency"]
    data_frequency = cfg["data"]["data_frequency"]
    prices = load_prices(**cfg["data"])
    default_rows = []

    for kind, label in DEFAULTS.items():
        params = cfg.get(kind, {})                              # cfg["sma"], cfg["rsi"]; Buy & Hold has none
        strategy = STRATEGIES[kind](**params)
        result, _ = backtest_period(prices, strategy.generate_signals(prices), test_start, test_end, cost_rate)
        default_rows.append({"model": label, "name": file_name(kind, params, data_frequency), **summarize(result)})

    #6: One table on test: defaults and Buy & Hold, then the chosen models
    save_final_csv(default_rows + chosen_rows, "final_test_summary")

    #7: Show figures
    if cfg["plot"]["show"]:
        plt.show()
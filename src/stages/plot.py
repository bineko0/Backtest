"""Stage: candlestick chart with the buy/sell signals of one strategy"""
import matplotlib.pyplot as plt

from data_loader import load_prices
from plotting.candles import plot_ohlc
from plotting.signals import add_rsi_panel, add_signals, add_sma_lines
from plotting.style import apply_style
from strategies import make_strategy
from save import finish_figure, load_result, make_name
from plotting.equity import plot_drawdown, plot_equity
from strategies import BuyAndHold, make_strategy

#Signals are computed on the full history, then cut to the period shown.
#Cutting first would leave the first candles without an SMA or RSI.
def run(cfg):
    apply_style()

    #1: General time setup
    ticker = cfg["data"]["ticker"]
    data_frequency = cfg["data"]["data_frequency"]
    timeframe = str(cfg["plot"]["window"])                      #str: "--set plot.window=2021" would give int 2021
    prices = load_prices(**cfg["data"])                         #full history, warm-up included


    #2: Signal of the strategy named in cfg["strategy"]
    strategy = make_strategy(cfg)
    signal = strategy.generate_signals(prices)


    #3: Basic candlestick chart (shared by every strategy)
    shown = prices.loc[timeframe]                               #candles we actually draw
    fig, ax = plt.subplots()
    ax.set(title=f"{ticker} {data_frequency}, {timeframe}", ylabel="Price (USDT)")
    fig.supxlabel("Time (UTC)")                                 #figure-level, so it stays at the bottom even if RSI adds a panel
    plot_ohlc(ax, shown)


    #4: Extra drawing of each strategy (buy_and_hold has none)
    if cfg["strategy"] == "sma":
        ax.set_title(f"{ax.get_title()}: SMA{strategy.fast}/{strategy.slow} signals")
        add_sma_lines(ax, prices, strategy, timeframe)

    elif cfg["strategy"] == "rsi":
        ax.set_title(f"{ax.get_title()}: RSI{strategy.period} signals")
        add_rsi_panel(fig, ax, prices, strategy, timeframe)
    
    add_signals(ax, shown, signal.loc[timeframe])               #last on ax: its legend() then also lists the SMA lines


    #5: Save the candle chart
    finish_figure(fig, cfg, make_name(strategy, cfg, period=timeframe))


    #6: Equity chart, read from the CSVs the backtest stage saved
    shift = cfg["engine"]["shift"]
    start, end = cfg["periods"][cfg["run_period"]]

    result = load_result(strategy, cfg, shift)
    benchmark = load_result(BuyAndHold(), cfg)

    fig, (ax_eq, ax_dd) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    ax_eq.set_title(f"{ticker} {data_frequency}, {start} to {end}: equity")
    
    plot_equity(ax_eq, result, benchmark)
    plot_drawdown(ax_dd, result, benchmark)
    
    fig.supxlabel("Time (UTC)")
    finish_figure(fig, cfg, f"{make_name(strategy, cfg, shift)}_equity")


    #7: Show both figures at once (only when show: true)
    if cfg["plot"]["show"]:
        plt.show()
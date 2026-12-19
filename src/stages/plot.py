"""Stage: candlestick chart with the buy/sell signals of one strategy"""
import matplotlib.pyplot as plt

from data_loader import load_prices
from engine import REPORTS_DIR
from plotting.candles import plot_ohlc
from plotting.signals import add_rsi_panel, add_signals, add_sma_lines
from plotting.style import apply_style
from strategies import make_strategy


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
    print(f"{type(strategy).__name__} buys:", (signal.diff() == 1).sum(), "sells:", (signal.diff() == -1).sum())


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


    #5: Show on screen, or save to reports/figures/
    fig.autofmt_xdate()                                         #last, once all panels exist: tilt dates, hide them on upper panels
    if cfg["plot"]["show"]:
        plt.show()
    else:
        params = [str(v) for v in vars(strategy).values()]      #same naming as stages/backtest.py
        name = "_".join([type(strategy).__name__, *params, data_frequency, timeframe])
        folder = REPORTS_DIR/"figures"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)                                          #free memory, since nothing will show it
        print("Saved", path)
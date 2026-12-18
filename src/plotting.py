"""Candlestick charts with the buy/sell signals of each strategy"""
import matplotlib.pyplot as plt

from data_loader import load_prices
from strategies import RSIStrategy, SMACrossover


#Drawing functions
def plot_ohlc(ax, prices):
    """Draw one candle per row of prices"""
    up = prices["Close"] >= prices["Open"]
    colors = up.map({True: "seagreen", False: "tomato"})        #color candles
    width = (prices.index[1] - prices.index[0]) * 0.8           #80% of one candle's time, leaves a gap

    ax.vlines(prices.index, prices["Low"], prices["High"], color=colors, linewidth=1)       #wicks
    ax.bar(prices.index, prices["Close"] - prices["Open"], bottom=prices["Open"],
           width=width, color=colors, edgecolor=colors)                                     #bodies


def add_signals(ax, prices, signal):
    """Add a marker on each candle where the signal changes"""
    close = prices["Close"]
    change = signal.diff()                                      #this candle - previous candle
    buys = close[change == 1]
    sells = close[change == -1]

    ax.scatter(buys.index, buys, marker="^", s=90, color="deepskyblue", zorder=3, label="Signal 0 to 1 (buy)")
    ax.scatter(sells.index, sells, marker="v", s=90, color="orange", zorder=3, label="Signal 1 to 0 (sell)")
    ax.legend(facecolor="black", labelcolor="white")


#Signals are computed on the full history, then cut to the period shown.
#Cutting first would leave the first candles without an SMA or RSI.
if __name__ == "__main__":
    plt.style.use("dark_background")
    plt.rcParams.update({"figure.figsize": (12, 6), "axes.grid": True, "grid.alpha": 0.2})


    #1: General time setup
    interval, timeframe = "1h", "2020"
    prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", interval)


    #2: Basic candlestick chart (shared by both strategies)
    shown = prices.loc[timeframe]                               #candles we actually draw
    fig, ax = plt.subplots()
    ax.set(title=f"BTCUSDT {interval}, {timeframe}", ylabel="Price (USDT)")
    fig.supxlabel("Time (UTC)")                                 #figure-level, so it stays at the bottom even if RSI adds a panel
    plot_ohlc(ax, shown)


    #3: SMA signals
    # strategy = SMACrossover(fast=20, slow=50)
    # signal = strategy.generate_signals(prices)
    # print("SMA buys:", (signal.diff() == 1).sum(), "sells:", (signal.diff() == -1).sum())

    # sma_fast = prices["Close"].rolling(strategy.fast).mean()
    # sma_slow = prices["Close"].rolling(strategy.slow).mean()

    # ax.set_title(f"{ax.get_title()}: SMA signals")
    # ax.plot(sma_fast.loc[timeframe], color="white", linewidth=1.2, label=f"SMA{strategy.fast}")
    # ax.plot(sma_slow.loc[timeframe], color="violet", linewidth=1.2, label=f"SMA{strategy.slow}")
    # add_signals(ax, shown, signal.loc[timeframe])


    #4: RSI signals
    strategy = RSIStrategy(period=14, buy_below=30, sell_above=70)
    signal = strategy.generate_signals(prices)
    print("RSI buys:", (signal.diff() == 1).sum(), "sells:", (signal.diff() == -1).sum())

    rsi = strategy.compute_rsi(prices)

    grid = fig.add_gridspec(4, 1)                               #split the figure into 4 rows
    ax.set_subplotspec(grid[:3])                                #price chart shrinks to the top 3 rows
    ax_rsi = fig.add_subplot(grid[3], sharex=ax)                #RSI panel in the last row, same time axis

    ax.set_title(f"{ax.get_title()}: RSI{strategy.period} signals")
    add_signals(ax, shown, signal.loc[timeframe])

    ax_rsi.plot(rsi.loc[timeframe], color="white", linewidth=1, label=f"RSI{strategy.period}")
    ax_rsi.axhline(strategy.buy_below, color="deepskyblue", linestyle="--", linewidth=1, label=f"Buy below {strategy.buy_below}")
    ax_rsi.axhline(strategy.sell_above, color="orange", linestyle="--", linewidth=1, label=f"Sell above {strategy.sell_above}")
    ax_rsi.set(ylabel="RSI", ylim=(0, 100))
    ax_rsi.legend(facecolor="black", labelcolor="white", loc="upper left")


    fig.autofmt_xdate()                                         #last, once all panels exist: tilt dates, hide them on upper panels
    plt.show()

"""Candlestick charts with the buy/sell signals of each strategy"""
import matplotlib.pyplot as plt

from data_loader import load_prices
from strategies import RSIStrategy, SMACrossover


#1: Drawing functions
def plot_ohlc(ax, prices):
    """Draw one candle per row of prices"""
    up = prices["Close"] >= prices["Open"]
    colors = up.map({True: "seagreen", False: "tomato"})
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

    #2: SMA chart
    # timeframe, period = "1h", "2024-04"
    # prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", timeframe)
    # strategy = SMACrossover(fast=20, slow=50)
    # signal = strategy.generate_signals(prices)
    # print("SMA buys:", (signal.diff() == 1).sum(), "sells:", (signal.diff() == -1).sum())

    # sma_fast = prices["Close"].rolling(strategy.fast).mean()
    # sma_slow = prices["Close"].rolling(strategy.slow).mean()

    # fig, ax = plt.subplots()
    # fig.autofmt_xdate()                                         #tilt dates so they do not overlap
    # ax.set(title=f"BTCUSDT {timeframe}, {period}: SMA signals", xlabel="Time (UTC)", ylabel="Price (USDT)")
    # plot_ohlc(ax, prices.loc[period])
    # ax.plot(sma_fast.loc[period], color="white", linewidth=1.2, label=f"SMA{strategy.fast}")
    # ax.plot(sma_slow.loc[period], color="violet", linewidth=1.2, label=f"SMA{strategy.slow}")
    # add_signals(ax, prices.loc[period], signal.loc[period])

    #3: RSI chart
    timeframe, period = "1h", "2022"
    prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", timeframe)
    strategy = RSIStrategy(period=20, buy_below=30, sell_above=70)
    signal = strategy.generate_signals(prices)
    print("RSI buys:", (signal.diff() == 1).sum(), "sells:", (signal.diff() == -1).sum())

    fig, ax = plt.subplots()
    fig.autofmt_xdate()                                         #tilt dates so they do not overlap
    ax.set(title=f"BTCUSDT {timeframe}, {period}: RSI signals", xlabel="Time (UTC)", ylabel="Price (USDT)")
    plot_ohlc(ax, prices.loc[period])
    add_signals(ax, prices.loc[period], signal.loc[period])

    #feel that it is still counter intertuitive (still something wrong)
    plt.show()

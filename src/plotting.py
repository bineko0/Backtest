"""Candlestick charts with the buy/sell signals of each strategy"""
import matplotlib.pyplot as plt

from data_loader import load_prices
from strategies import RSIStrategy, SMACrossover


#1: Drawing functions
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

    #2: SMA chart
    # timeframe, fast, slow = "1h", 20, 50
    # period = "2024-04"

    # prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", timeframe)
    # strategy = SMACrossover(fast=fast, slow=slow)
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
    period, buy_below, sell_above = 14, 30, 70
    timeframe, interval = "1h", "2022-12"

    prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", timeframe)
    strategy = RSIStrategy(period=period, buy_below=buy_below, sell_above=sell_above)
    signal = strategy.generate_signals(prices)
    print("RSI buys:", (signal.diff() == 1).sum(), "sells:", (signal.diff() == -1).sum())

    rsi = strategy.compute_rsi(prices)                          #full history, like the signal

    fig, (ax, ax_rsi) = plt.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})    #price on top, RSI below, same time axis
    fig.autofmt_xdate()                                         #tilt dates so they do not overlap
    ax.set(title=f"BTCUSDT {timeframe}, {interval}: RSI{period} signals", ylabel="Price (USDT)")
    plot_ohlc(ax, prices.loc[interval])
    add_signals(ax, prices.loc[interval], signal.loc[interval])

    ax_rsi.plot(rsi.loc[interval], color="white", linewidth=1, label=f"RSI{period}")
    ax_rsi.axhline(buy_below, color="deepskyblue", linestyle="--", linewidth=1, label=f"Buy below {buy_below}")
    ax_rsi.axhline(sell_above, color="orange", linestyle="--", linewidth=1, label=f"Sell above {sell_above}")
    ax_rsi.set(xlabel="Time (UTC)", ylabel="RSI", ylim=(0, 100))
    ax_rsi.legend(facecolor="black", labelcolor="white", loc="upper left")


    plt.show()

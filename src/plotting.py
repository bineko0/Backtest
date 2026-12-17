import matplotlib.pyplot as plt

from data_loader import load_prices
from strategies import SMACrossover


def plot_ohlc(prices, title):
    """Draw one candle per row of prices"""
    up = prices["Close"] >= prices["Open"]                      #color candle
    colors = up.map({True: "seagreen", False: "tomato"})

    width = (prices.index[1] - prices.index[0]) * 0.8           #80% of one candle's time, leaves a gap

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(12, 6))
    ax.vlines(prices.index, prices["Low"], prices["High"], color=colors, linewidth=1)       #wicks/peak
    ax.bar(prices.index, prices["Close"] - prices["Open"], bottom=prices["Open"],
           width=width, color=colors, edgecolor=colors)                                     #bodies
    ax.set_title(title)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Price (USDT)")
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()                                         #tilt dates so they do not overlap
    return ax


def add_signals(ax, prices, signal):
    """Add a marker on each candle where the signal changes"""
    close = prices["Close"]
    
    change = signal.diff()                          # = this candle - previous candle
    buys = close[change == 1]
    sells = close[change == -1]
    ax.scatter(buys.index, buys, marker="^", s=90, color="deepskyblue", zorder=3, label="Signal 0 to 1 (buy)")
    ax.scatter(sells.index, sells, marker="v", s=90, color="orange", zorder=3, label="Signal 1 to 0 (sell)")
    ax.legend(facecolor="black", labelcolor="white")


if __name__ == "__main__":
    prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31","1h")
    strategy = SMACrossover()

    signal = strategy.generate_signals(prices)
    change = signal.diff()

    print("Values:", signal.unique())
    print("First candle at 1:", signal[signal == 1].index[0])
    print("Share of candles at 1:", round(signal.mean(), 3))
    print("Buys:", (change == 1).sum(), "Sells:", (change == -1).sum())

    sma_fast = prices["Close"].rolling(strategy.fast).mean()    #same windows as the signal
    sma_slow = prices["Close"].rolling(strategy.slow).mean()

    month = "2024-04"                                           #cut only after computing, or the first 49 candles have no SMA
    ax = plot_ohlc(prices.loc[month], f"BTCUSDT 1h, {month}: SMA {strategy.fast}/{strategy.slow} signals")
    ax.plot(sma_fast.loc[month], color="white", linewidth=1.2, label=f"SMA{strategy.fast}")
    ax.plot(sma_slow.loc[month], color="violet", linewidth=1.2, label=f"SMA{strategy.slow}")
    add_signals(ax, prices.loc[month], signal.loc[month])       #last, because it draws the legend
    plt.show()

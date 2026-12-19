"""Candlestick chart"""


def plot_ohlc(ax, prices):
    """Draw one candle per row of prices"""
    up = prices["Close"] >= prices["Open"]
    colors = up.map({True: "seagreen", False: "tomato"})        #color candles
    width = (prices.index[1] - prices.index[0]) * 0.8           #80% of one candle's time, leaves a gap

    ax.vlines(prices.index, prices["Low"], prices["High"], color=colors, linewidth=1)       #wicks
    ax.bar(prices.index, prices["Close"] - prices["Open"], bottom=prices["Open"],
           width=width, color=colors, edgecolor=colors)                                     #bodies

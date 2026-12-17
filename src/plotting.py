import matplotlib.pyplot as plt

from data_loader import load_prices
from strategies import SMACrossover


def plot_signals(prices, signal, title):
    """Plot the close price, with a marker on each day the signal changes"""
    close = prices["Close"]
    change = signal.diff()                                  # = today - yesterday
    buys = close[change==1]                                 #keep only closes on buy days
    sells = close[change==-1]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(close, color="gray", linewidth=1, label="Close")
    ax.scatter(buys.index, buys, marker="^", s=90, color="green", zorder=3, label="Signal 0 to 1 (buy)")
    ax.scatter(sells.index, sells, marker="v", s=90, color="red", zorder=3, label="Signal 1 to 0 (sell)")
    ax.set_title(title)
    ax.set_ylabel("Price (USD)")
    ax.grid(alpha=0.3)
    ax.legend()
    return ax


if __name__ == "__main__":
    prices = load_prices("BTC-USD", "2015-01-01", "2025-01-01")
    signal = SMACrossover().generate_signals(prices)
    change = signal.diff()
    
    print("Values:", signal.unique())
    print("First day at 1:", signal[signal == 1].index[0].date())
    print("Share of days at 1:", round(signal.mean(), 3))
    print("Buys:", (change == 1).sum(), "Sells:", (change == -1).sum())

    sma20 = prices["Close"].rolling(20).mean()
    sma50 = prices["Close"].rolling(50).mean()

    ax = plot_signals(prices.loc["2021"], signal.loc["2021"],"BTC-USD 2021: SMA 20/50 signals")     #loc: for 2021. if cut before => first 49 days would be 0
    ax.plot(sma20.loc["2021"], color="tab:blue", label="SMA20")
    ax.plot(sma50.loc["2021"], color="tab:orange", label="SMA50")
    ax.legend()
    plt.show()
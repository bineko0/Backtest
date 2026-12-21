"""Buy/sell signals of each strategy, drawn on top of the candles"""


def add_signals(ax, prices, signal):
    """Add a marker on each candle where the signal changes"""
    close = prices["Close"]
    change = signal.diff()                                      #this candle - previous candle
    buys = close[change == 1]
    sells = close[change == -1]

    ax.scatter(buys.index, buys, marker="^", s=90, color="deepskyblue", zorder=3, label="Signal 0 to 1 (buy)")
    ax.scatter(sells.index, sells, marker="v", s=90, color="orange", zorder=3, label="Signal 1 to 0 (sell)")
    ax.legend(facecolor="black", labelcolor="white")

def add_sma_lines(ax, prices, strategy, timeframe):
    """Draw the fast and slow SMA of the SMA crossover strategy"""
    sma_fast = prices["Close"].rolling(strategy.fast).mean()
    sma_slow = prices["Close"].rolling(strategy.slow).mean()

    ax.plot(sma_fast.loc[timeframe], color="white", linewidth=1.2, label=f"SMA{strategy.fast}")
    ax.plot(sma_slow.loc[timeframe], color="violet", linewidth=1.2, label=f"SMA{strategy.slow}")


def add_rsi_panel(fig, ax, prices, strategy, timeframe):
    """Add a panel under the price chart with the RSI and its buy/sell levels"""
    rsi = strategy.compute_rsi(prices)
    ax.set_ylim(ax.get_ylim())                                  #freeze the price axis before adding the panel

    grid = fig.add_gridspec(4, 1)                               #split the figure into 4 rows
    ax.set_subplotspec(grid[:3])                                #price chart shrinks to the top 3 rows
    ax_rsi = fig.add_subplot(grid[3], sharex=ax)                #RSI panel in the last row, same time axis

    ax_rsi.plot(rsi.loc[timeframe], color="white", linewidth=1, label=f"RSI{strategy.period}")
    ax_rsi.axhline(strategy.buy_below, color="deepskyblue", linestyle="--", linewidth=1, label=f"Buy below {strategy.buy_below}")
    ax_rsi.axhline(strategy.sell_above, color="orange", linestyle="--", linewidth=1, label=f"Sell above {strategy.sell_above}")
    ax_rsi.set(ylabel="RSI", ylim=(0, 100))
    ax_rsi.legend(facecolor="black", labelcolor="white", loc="upper left")
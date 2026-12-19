"""Equity curve of one run, with the drawdown below"""

from matplotlib.ticker import PercentFormatter

from metrics import drawdown


def plot_equity(ax, result, benchmark):
    """Strategy gross, strategy net and Buy & Hold net equity (on a log scale)"""
    ax.plot(result["equity_gross"], color="deepskyblue", linewidth=1, label="Strategy gross")
    ax.plot(result["equity_net"], color="orange", linewidth=1, label="Strategy net")
    ax.plot(benchmark["equity_net"], color="white", linewidth=1, alpha=0.7, label="Buy & Hold net")

    ax.axhline(1, color="grey", linestyle="--", linewidth=0.8)      #starting equity: below = losing money
    ax.set_yscale("log")
    ax.set(ylabel="Equity (start = 1, log)")
    ax.legend(facecolor="black", labelcolor="white", loc="upper left")


def plot_drawdown(ax, result, benchmark):
    """Daily net drawdown of the strategy and of Buy & Hold"""
    dd = drawdown(result["equity_net"].resample("1D").last())
    dd_bh = drawdown(benchmark["equity_net"].resample("1D").last())

    ax.fill_between(dd.index, dd, 0, color="orange", alpha=0.4, label="Strategy net")
    ax.plot(dd_bh, color="white", linewidth=0.8, alpha=0.7, label="Buy & Hold net")
    
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))             #-0.25 -> "-25%"
    ax.set(ylabel="Drawdown")
    ax.legend(facecolor="black", labelcolor="white", loc="lower left")
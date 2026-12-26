"""Charts of live result: rounds on time axis, and each round's OOS Sharpe against its live Sharpe"""

import pandas as pd


def mark_rounds(ax, rounds):
    """A dashed line at the start of each live chunk, cash rounds shaded grey"""
    starts = pd.to_datetime(rounds["live_start"])
    ends = pd.to_datetime(rounds["live_end"])
    for start, end, n_models in zip(starts, ends, rounds["n_models"]):
        ax.axvline(start, color="grey", linestyle="--", linewidth=0.8)
        if n_models == 0:
            ax.axvspan(start, end, color="grey", alpha=0.25, linewidth=0)


def plot_round_sharpes(ax, rounds):             # whether good model on OOS still good on Live
    """Per round: the portfolio's net Sharpe on OOS and on live, side by side; no bars = cash"""
    number = rounds["round"]
    ax.bar(number - 0.2, rounds["oos_sharpe"], width=0.36, color="deepskyblue", label="OOS")
    ax.bar(number + 0.2, rounds["live_sharpe"], width=0.36, color="orange", label="Live")
    for round_ in number[rounds["n_models"] == 0]:
        ax.text(round_, 0.1, "cash", color="white", ha="center", va="bottom", rotation=90, fontsize=8)

    ax.axhline(0, color="white", linewidth=0.8)
    ax.set(xlabel="Round", ylabel="Net Sharpe", xticks=number, xlim=(0.5, len(rounds) + 0.5))
    ax.legend(facecolor="black", labelcolor="white")
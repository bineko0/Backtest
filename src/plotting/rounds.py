"""Go through rounds with one point per round"""

import numpy as np
from matplotlib.ticker import MaxNLocator

def plot_counts(ax, is_clusters, oos_clusters, n_rounds):               
    """Count number of chosen clusters and winning subclusters through each round; no winner = cash"""
    rounds = np.arange(1, n_rounds + 1)
    chosen = is_clusters.groupby("round")["chosen"].sum().reindex(rounds, fill_value=0)
    won = oos_clusters.groupby("round")["won"].sum().reindex(rounds, fill_value=0)

    ax.bar(rounds - 0.2, chosen, width=0.36, color="deepskyblue", label="Chosen on IS")
    ax.bar(rounds + 0.2, won, width=0.36, color="orange", label="Won on OOS")
    for round_ in rounds[won == 0]:
        ax.text(round_ + 0.2, 0.1, "cash", color="white", ha="center", va="bottom", rotation=90, fontsize=8)
    ax.set(xlabel="Round", ylabel="Clusters", xticks=rounds)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))               # no "2.5 clusters"
    ax.legend(facecolor="black", labelcolor="white")


def plot_medians(ax, oos_clusters, max_drop):                           # answer question whether good subcluster on IS still be good on OOS
    """Each sub-cluster at (median IS, median OOS); filled = won, which means above both lines"""
    won = oos_clusters["won"].astype(bool)
    winners, losers = oos_clusters[won], oos_clusters[~won]
    ax.scatter(winners["median_is"], winners["median_oos"], s=40, color="orange", label="Won")
    ax.scatter(losers["median_is"], losers["median_oos"], s=40, facecolors="none", edgecolors="grey", label="Lost")

    is_max = oos_clusters["median_is"].max()
    ax.axhline(0, color="white", linestyle="--", linewidth=1, label="OOS = 0")
    ax.plot([0, is_max], [0, (1 - max_drop) * is_max], color="deepskyblue", linewidth=1.5,
            label=f"OOS = {1 - max_drop:g} x IS")
    ax.set(xlabel="Median IS net Sharpe", ylabel="Median OOS net Sharpe")
    ax.legend(facecolor="black", labelcolor="white")


def plot_portfolio_params(axes, portfolio, ranges, n_rounds):           # answer question whether chosen win subcluster move as through rounds
    """One panel per parameter: the leaders and partners of each round, on the parameter's full range"""
    for ax, (param, (first, last, _)) in zip(axes, ranges.items()):
        for role, shift, color in [("leader", -0.12, "orange"), ("partner", 0.12, "deepskyblue")]:
            models = portfolio[portfolio["role"] == role]
            ax.scatter(models["round"] + shift, models[param], s=25, color=color, alpha=0.8, label=role)
        margin = 0.05 * (last - first)
        ax.set(ylabel=param, ylim=(first - margin, last + margin))
    axes[0].legend(facecolor="black", labelcolor="white", loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    axes[-1].set(xlabel="Round", xticks=range(1, n_rounds + 1), xlim=(0.5, n_rounds + 0.5))
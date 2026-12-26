"""At each round, plot cluster"""

import numpy as np
import pandas as pd


def map_panels(members, name):
    """Which panels to draw: one (x, y, period) per panel; SMA has no period"""
    if name == "sma":
        return [("slow", "fast", None)]
    periods = np.sort(members["period"].unique())
    picks = np.linspace(0, len(periods) - 1, 4).round().astype(int)
    return [("buy_below", "sell_above", int(periods[i])) for i in np.unique(picks)]


def cut_period(table, period):
    """The rows of one panel: all of them for SMA, one period for RSI"""
    return table if period is None else table[table["period"] == period]


def draw_group(ax, models, x, y, color, label=None):
    """Colour one group of models; with a label: bright, outlined and named in its middle"""
    size = 9 if x == "slow" else 90                                     # SMA plane: 198 x 99 cells, RSI: 31 x 31
    ax.scatter(models[x], models[y], s=size, marker="s", linewidths=0, color=color,
               alpha=1 if label else 0.35, zorder=2)
    if label is None:
        return
    grid = pd.crosstab(models[y], models[x])                            # 1 = model in the group, 0 = not
    grid = grid.reindex(index=range(grid.index.min() - 1, grid.index.max() + 2),
                        columns=range(grid.columns.min() - 1, grid.columns.max() + 2), fill_value=0)
    ax.contour(grid.columns, grid.index, grid, levels=[0.5], colors="white", linewidths=1, zorder=3)
    ax.text(models[x].median(), models[y].median(), label, color="white", ha="center", va="center", fontsize=9,
            zorder=4, bbox={"facecolor": "black", "alpha": 0.7, "linewidth": 0, "pad": 1.5})


def plot_is_map(ax, members, panel):
    """Color usable IS model by cluster, dropped ones grey, the chosen clusters outlined"""
    x, y, period = panel
    for cluster, models in cut_period(members, period).groupby("cluster"):
        color = "grey" if cluster == -1 else f"C{cluster}"
        draw_group(ax, models, x, y, color, str(cluster) if models["chosen"].any() else None)
    ax.set(xlabel=x, ylabel=y, title="IS" if period is None else f"IS, period {period}")


def plot_oos_map(ax, members, portfolio, panel):
    """Color models in chosen clusters by their sub-cluster, the winners outlined, the traded models as stars"""
    x, y, period = panel
    winners = set(zip(portfolio["parent"], portfolio["sub"]))           # every winner has a pair in the portfolio
    for (parent, sub), models in cut_period(members, period).groupby(["parent", "sub"]):
        color = "grey" if sub == -1 else f"C{3 * parent + sub}"
        draw_group(ax, models, x, y, color, f"{parent}.{sub}" if (parent, sub) in winners else None)

    for role, color in [("leader", "gold"), ("partner", "white")]:
        models = cut_period(portfolio[portfolio["role"] == role], period)
        ax.scatter(models[x], models[y], marker="*", s=130, color=color, edgecolors="black", zorder=5, label=role)
    if members.empty:
        ax.text(0.5, 0.5, "cash: no cluster chosen on IS", transform=ax.transAxes, ha="center")
    ax.set(xlabel=x, ylabel=y, title="OOS" if period is None else f"OOS, period {period}")
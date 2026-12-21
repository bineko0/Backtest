import matplotlib.pyplot as plt
import pandas as pd

from sweep import to_matrix

def color_limit(tables):
    """Best net Sharpe of all 5 tables: colours go from -limit to +limit"""
    best = pd.concat(tables)["sharpe_net"].max()
    return best if best > 0 else 1


def draw_matrix(ax, matrix, limit):
    """Draw one matrix: blue = positive, white = 0, red = negative, black = no model"""
    ax.grid(False)
    return ax.pcolormesh(matrix.columns, matrix.index, matrix,
                         cmap="RdBu", vmin=-limit, vmax=limit)


def plot_sma_heatmap(table, limit, data_frequency):
    """One figure: fast against slow"""
    fig, ax = plt.subplots(layout="constrained")
    mesh = draw_matrix(ax, to_matrix(table, "fast", "slow"), limit)

    ax.set(title=f"SMA {data_frequency}, train", xlabel="slow (bars)", ylabel="fast (bars)")
    fig.colorbar(mesh, ax=ax, label="Net Sharpe", extend="min")
    return fig


def plot_rsi_heatmap(table, limit, data_frequency):
    """One figure, one panel per period: buy_below against sell_above"""
    fig, axes = plt.subplots(5, 6, figsize=(15, 12), sharex=True, sharey=True, layout="constrained")

    for ax, (period, group) in zip(axes.flat, table.groupby("period")):
        mesh = draw_matrix(ax, to_matrix(group, "buy_below", "sell_above"), limit)
        ax.set_title(f"period {period}")
    for ax in axes.flat[table["period"].nunique():]:
        ax.set_visible(False)

    fig.suptitle(f"RSI {data_frequency}, train")
    fig.supxlabel("sell_above")
    fig.supylabel("buy_below")
    fig.colorbar(mesh, ax=axes, label="Net Sharpe", extend="min")
    return fig
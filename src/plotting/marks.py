"""Mark the chosen model and its window on a heatmap"""
from matplotlib.patches import Rectangle


def draw_box(ax, x, y, x_steps, y_steps):
    """Outline the window around the cell (x = slow,y = fast)"""
    corner = (x - x_steps - 0.5, y - y_steps - 0.5)                     # find corner of the cell
    ax.add_patch(Rectangle(corner, 2 * x_steps + 1, 2 * y_steps + 1,    # draw rectangle around
                           fill=False, edgecolor="gold", linewidth=2))


def mark_sma(fig, chosen, window):
    """Box = windown, star = chosen model"""
    fast_steps, slow_steps = window
    ax = fig.axes[0]                        # sma: axes[1] is colour bar
    draw_box(ax, chosen["slow"], chosen["fast"], slow_steps, fast_steps)                    # draw box
    ax.plot(chosen["slow"], chosen["fast"], marker="*", color="gold", markersize=8)         # mark star


def mark_rsi(fig, chosen, window, periods):
    """The window covers several periods, so it is a box on several panels"""
    period_steps, buy_steps, sell_steps = window
    for ax, period in zip(fig.axes, periods):           # work through all panel
        if abs(period - chosen["period"]) <= period_steps:
            draw_box(ax, chosen["sell_above"], chosen["buy_below"], sell_steps, buy_steps)
        if period == chosen["period"]:
            ax.plot(chosen["sell_above"], chosen["buy_below"], marker="*", color="gold", markersize=8)

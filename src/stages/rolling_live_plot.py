"""Stage: charts of the live result of every walk-forward"""
import matplotlib.pyplot as plt

from plotting.equity import plot_drawdown, plot_equity
from plotting.live import mark_rounds, plot_round_sharpes
from plotting.style import apply_style
from save import REPORTS_DIR, finish_figure, load_equity, load_rolling_rows
from strategies import STRATEGIES

def run(cfg):
    #1: Set up
    apply_style()
    names = [name for name in STRATEGIES if name in cfg["sweep"]]           # names = ["sma", "rsi"]
    folder = REPORTS_DIR/"rolling"                                          # finish_figure adds /figures

    #2: For each walk-forward, read what rolling_live saved
    for data_frequency in cfg["rolling"]["data_frequency"]:
        benchmark = load_equity(f"buy_and_hold_{data_frequency}")
        for name in names:
            walk = f"{name}_{data_frequency}"
            live = load_equity(walk)
            rounds = load_rolling_rows(f"live_{walk}")

            #3: Live equity against Buy & Hold, with the drawdown below
            fig, (ax_eq, ax_dd) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
            plot_equity(ax_eq, live, benchmark)
            plot_drawdown(ax_dd, live, benchmark)
            for ax in (ax_eq, ax_dd):
                mark_rounds(ax, rounds)
            ax_eq.set_title(f"{walk}: live equity (dashed = new round, grey = cash)")
            fig.supxlabel("Time (UTC)")
            finish_figure(fig, cfg, f"live_{walk}", folder)

            #4: Sharpe of each round's portfolio, OOS against live
            fig, ax = plt.subplots()
            plot_round_sharpes(ax, rounds)
            ax.set_title(f"{walk}: net Sharpe of each round's portfolio, OOS against live")
            finish_figure(fig, cfg, f"live_decay_{walk}", folder, dates=False)

            #5: Show this walk-forward's figures (only when show: true)
            if cfg["plot"]["show"]:
                plt.show()
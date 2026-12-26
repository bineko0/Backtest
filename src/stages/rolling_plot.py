"""Stage: charts of the choices of every walk-forward"""
import matplotlib.pyplot as plt

from plotting.clusters import map_panels, plot_is_map, plot_oos_map
from plotting.rounds import plot_counts, plot_medians, plot_portfolio_params
from plotting.style import apply_style
from save import REPORTS_DIR, finish_figure, load_members, load_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    apply_style()
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]                  # names = ["sma", "rsi"]
    folder = REPORTS_DIR/"rolling"                                          # finish_figure adds /figures

    #2: For each walk-around, read what the earlier stages choose
    for data_frequency in rolling["data_frequency"]:
        for name in names:
            walk = f"{name}_{data_frequency}"
            is_members, oos_members = load_members(f"is_{walk}"), load_members(f"oos_{walk}")
            is_clusters = load_rolling_rows(f"is_clusters_{walk}")
            oos_clusters = load_rolling_rows(f"oos_clusters_{walk}")
            portfolio = load_rolling_rows(f"portfolio_{walk}")
            n_rounds = is_members["round"].max()

            #3: Cluster maps of first and last round
            for round_ in [1, n_rounds]:
                is_round = is_members[is_members["round"] == round_]
                oos_round = oos_members[oos_members["round"] == round_]
                pairs = portfolio[portfolio["round"] == round_]

                panels = map_panels(is_round, name)
                fig, axes = plt.subplots(2, len(panels), figsize=(max(9, 5 * len(panels)), 10), squeeze=False,
                                         sharex=True, sharey=True, layout="constrained")
                for (ax_is, ax_oos), panel in zip(axes.T, panels):
                    plot_is_map(ax_is, is_round, panel)
                    plot_oos_map(ax_oos, oos_round, pairs, panel)
                axes[1, 0].legend(facecolor="black", labelcolor="white")
                fig.suptitle(f"{walk}, round {round_}: outlined = chosen (IS), won (OOS)")
                finish_figure(fig, cfg, f"clusters_{walk}_round{round_}", folder, dates=False)

            #4: Clusters chosen and won per round
            fig, ax = plt.subplots()
            plot_counts(ax, is_clusters, oos_clusters, n_rounds)
            ax.set_title(f"{walk}: clusters per round")
            finish_figure(fig, cfg, f"rounds_{walk}", folder, dates=False)

            #5: Medians and parameters, only if the walk-forward ever had a portfolio
            if not portfolio.empty:
                fig, ax = plt.subplots(figsize=(9, 8))
                plot_medians(ax, oos_clusters, rolling["max_drop"])
                ax.set_title(f"{walk}: each sub-cluster from IS to OOS")
                finish_figure(fig, cfg, f"medians_{walk}", folder, dates=False)

                ranges = sweep[name]
                fig, axes = plt.subplots(len(ranges), 1, sharex=True, figsize=(12, 3 * len(ranges)))
                plot_portfolio_params(axes, portfolio, ranges, n_rounds)
                axes[0].set_title(f"{walk}: parameters traded in each round")
                finish_figure(fig, cfg, f"portfolio_params_{walk}", folder, dates=False)

            #6: Show this walk-forward's figures (only when show: true)
            if cfg["plot"]["show"]:
                plt.show()  
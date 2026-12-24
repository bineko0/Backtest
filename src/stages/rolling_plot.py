"""Stage: charts of each walk-forward's choices, read from the CSVs of rolling_choose"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.cluster import KMeans

from choose import prediction_strength, scale_params, top_models
from plotting.rolling import plot_blocks, plot_chosen_k, plot_clusters, plot_decay, plot_set_params, plot_strength
from plotting.style import apply_style
from save import REPORTS_DIR, finish_figure, load_rolling_csv, load_rolling_rows

AXES = {"sma": ("slow", "fast"), "rsi": ("sell_above", "buy_below")}     # (x, y) of the cluster charts


def recluster(table, r, k, sets, ranges, rolling, min_round_trips):
    """Redo round r's IS clustering for the charts, with the same calls as choose_cluster"""
    good = top_models(table[table["chunk"] == r], min_round_trips, rolling["top_share"])   # round r: IS = chunk r
    points = scale_params(good, ranges)

    first, last = rolling["k_range"]
    ks = [j for j in range(first, last + 1) if j <= len(points) // 2]                   # as in choose_k
    strength = pd.Series({j: prediction_strength(points, j, rolling["ps_splits"]) for j in ks})
    found = max(strength[strength >= rolling["ps_threshold"]].index, default=None)      # what choose_k returned
    if found != (None if np.isnan(k) else int(k)):
        raise ValueError(f"round {r}: k is {found} now, {k} in the choices file. Rerun rolling_choose")

    params = list(ranges)
    view = good[params].copy()
    view["cluster"] = 0 if found is None else KMeans(n_clusters=found, n_init=10, random_state=0).fit_predict(points)
    set_r = sets[sets["round"] == r] if not sets.empty else pd.DataFrame(columns=params)   # SMA: empty sets file
    view["in_set"] = pd.MultiIndex.from_frame(view[params]).isin(pd.MultiIndex.from_frame(set_r[params]))
    view["chosen"] = view["cluster"].isin(view.loc[view["in_set"], "cluster"])          # the stars' cluster
    return view, strength


def panels(view, name):
    """SMA: one panel. RSI: one panel for each of 4 period values spread over the periods of the top models"""
    if name == "sma":
        return [("", view)]
    periods = np.unique(view["period"])                                                    # e.g. [2, 3, ..., 9]
    picked = np.unique(periods[np.linspace(0, len(periods) - 1, 4).round().astype(int)])   # [2, 4, 7, 9]
    return [(f"period {p}", view[view["period"] == p]) for p in picked]


def run(cfg):
    apply_style()
    folder = REPORTS_DIR/"rolling"
    rolling = cfg["rolling"]

    for data_frequency in rolling["data_frequency"]:
        for name in ["sma", "rsi"]:
            walk = f"{name}_{data_frequency}"
            choices = load_rolling_rows(f"choices_{walk}")
            sets = load_rolling_rows(f"sets_{walk}")
            ranges = cfg["sweep"][name]

            #0: Clusters and prediction strength of the first and last round (all-cash walks too)
            table = load_rolling_csv(walk)
            min_round_trips = rolling["min_round_trips"][data_frequency]
            fig_ps, axes_ps = plt.subplots(1, 2, sharey=True)
            for ax_ps, r, k in zip(axes_ps, choices["round"].iloc[[0, -1]], choices["k"].iloc[[0, -1]]):
                view, strength = recluster(table, r, k, sets, ranges, rolling, min_round_trips)
                plot_strength(ax_ps, strength, rolling["ps_threshold"], k)
                ax_ps.set_title(f"Round {r}")

                parts = panels(view, name)
                fig, axes = plt.subplots(1, len(parts), sharex=True, sharey=True, squeeze=False)
                for ax, (label, part) in zip(axes[0], parts):
                    plot_clusters(ax, part, *AXES[name])
                    ax.set_title(label)
                fig.suptitle(f"{name.upper()} {data_frequency}, round {r}: top IS models by k-means cluster")
                finish_figure(fig, cfg, f"clusters_{walk}_round{r}", folder=folder, dates=False)

            fig_ps.suptitle(f"{name.upper()} {data_frequency}: prediction strength against k")
            finish_figure(fig_ps, cfg, f"strength_{walk}", folder=folder, dates=False)

            if sets.empty:
                print(f"{walk}: every round in cash, no set charts")
                continue

            #1: Decay
            fig, ax = plt.subplots()
            ax.set_title(f"{name.upper()} {data_frequency}")
            plot_decay(ax, choices)
            finish_figure(fig, cfg, f"decay_{walk}", folder=folder, dates=False)

            #2: Does params move?
            fig, axes = plt.subplots(len(ranges), 1, sharex=True)      # SMA: 2 panels, RSI: 3 panels
            axes[0].set_title(f"{name.upper()} {data_frequency}: parameters of each round's set")
            plot_set_params(axes, choices, sets, ranges)
            finish_figure(fig, cfg, f"set_params_{walk}", folder=folder, dates=False)

            #3: Chosen k through rounds
            fig, (ax_k, ax_blocks) = plt.subplots(2, 1, sharex=True)
            ax_k.set_title(f"{name.upper()} {data_frequency}: chosen k and the cluster's IS block Sharpes")

            plot_chosen_k(ax_k, choices, rolling["k_range"])
            image = plot_blocks(ax_blocks, choices)

            fig.colorbar(image, ax=[ax_k, ax_blocks], label="Net Sharpe of the cluster in the block")
            ax_blocks.xaxis.set_major_locator(MaxNLocator(integer=True))
            finish_figure(fig, cfg, f"blocks_{walk}", folder=folder, dates=False)

    if cfg["plot"]["show"]:
        plt.show()
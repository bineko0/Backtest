"""Stage: choose one SMA and one RSI model from the sweep table (train only)"""

import matplotlib.pyplot as plt

from plotting.heatmaps import color_limit, plot_rsi_heatmap, plot_sma_heatmap
from plotting.marks import mark_rsi, mark_sma
from plotting.style import apply_style
from save import finish_figure, load_sweep, save_sweep
from score import choose_model, score_models
from sweep import drop_rare_models

PARAMS = {
    "sma": ["fast", "slow"],
    "rsi": ["period", "buy_below", "sell_above"],
}

def run(cfg):
    #1: set up
    apply_style()
    min_round_trips = cfg["sweep"]["min_round_trips"]
    for name, params in PARAMS.items():         # round 1: sma [fast, slow]     round 2: rsi [period, buy_below, sell_above]
        window = cfg["sweep"][name]["window"]

        #2 Drop rare models, then score every window
        tables = {}
        for data_frequency in cfg["sweep"][name]["data_frequency"]:
            table = drop_rare_models(load_sweep(f"{name}_{data_frequency}"), min_round_trips)
            tables[data_frequency] = score_models(table, params, window)        # add avg, std
            print(f"{name} {data_frequency}: {tables[data_frequency]['score'].count()} models can be chosen")

        #3 Highest score over all timeframe
        chosen = choose_model(tables)
        save_sweep(chosen.to_frame().T, f"chosen_{name}")
        print(chosen.to_string())

        #4: Mark the chosen model on its heatmap
        data_frequency = chosen["data_frequency"]
        table = tables[data_frequency]
        limit = color_limit(tables.values())                # same colours as the heatmap stage
        if name == "sma":
            fig = plot_sma_heatmap(table, limit, data_frequency)
            mark_sma(fig, chosen, window)
        else:
            fig = plot_rsi_heatmap(table, limit, data_frequency)
            mark_rsi(fig, chosen, window, sorted(table["period"].unique()))
        finish_figure(fig, cfg, f"heatmap_{name}_{data_frequency}_chosen", dates=False)

    #5: Show figures
    if cfg["plot"]["show"]:
        plt.show()
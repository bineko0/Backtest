import matplotlib.pyplot as plt

from plotting.heatmaps import color_limit, plot_rsi_heatmap, plot_sma_heatmap
from plotting.style import apply_style
from save import finish_figure, load_sweep
from sweep import drop_rare_models


def run(cfg):
    #1: Set up
    apply_style()
    min_round_trips = cfg["sweep"]["min_round_trips"]

    #2: SMA, one figure per timeframe
    tables = {}                                                                              # tables is a dict {"15m": table, "30m": table, ...}
    for data_frequency in cfg["sweep"]["sma"]["data_frequency"]:
        table = load_sweep(f"sma_{data_frequency}")
        tables[data_frequency] = drop_rare_models(table, min_round_trips)
    limit = color_limit(tables.values())

    for data_frequency, table in tables.items():
        fig = plot_sma_heatmap(table, limit, data_frequency)
        finish_figure(fig, cfg, f"heatmap_sma_{data_frequency}", dates=False)

    #3: RSI, one figure per timeframe
    tables = {}
    for data_frequency in cfg["sweep"]["rsi"]["data_frequency"]:
        table = load_sweep(f"rsi_{data_frequency}")
        tables[data_frequency] = drop_rare_models(table, min_round_trips)
    limit = color_limit(tables.values())

    for data_frequency, table in tables.items():
        fig = plot_rsi_heatmap(table, limit, data_frequency)
        finish_figure(fig, cfg, f"heatmap_rsi_{data_frequency}", dates=False)

    #4: Show figures
    if cfg["plot"]["show"]:
        plt.show()
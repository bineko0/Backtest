"""Read and write files in reports/: CSVs of each run and figures"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"     # Backtest/reports, wherever you run from


def make_name(strategy, cfg, shift=1, period=None):
    """File name of one run, e.g. SMACrossover_20_50_1h_train_shift0"""
    params = [str(v) for v in vars(strategy).values()]          # RSI -> ["14", "30", "70"], BuyAndHold -> []
    period = period or cfg["run_period"]                        # candle chart passes plot.window instead
    parts = [type(strategy).__name__, *params, cfg["data"]["data_frequency"], period]
    if shift != 1:
        parts.append(f"shift{shift}")
    return "_".join(parts)


def save_to_csv(result, trades, strategy, cfg, shift=1, folder=REPORTS_DIR):
    """Save the result and trades of one run"""
    name = make_name(strategy, cfg, shift)
    results_dir = folder/"results"
    trades_dir = folder/"trades"
    results_dir.mkdir(parents=True, exist_ok=True)
    trades_dir.mkdir(parents=True, exist_ok=True)

    result.to_csv(results_dir/f"{name}_result.csv")             # keep the time index
    trades.to_csv(trades_dir/f"{name}_trades.csv", index=False)
    return name


def load_result(strategy, cfg, shift=1, folder=REPORTS_DIR):
    """Read back the result saved by save_to_csv"""
    path = folder/"results"/f"{make_name(strategy, cfg, shift)}_result.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True)     # time column -> index, as timestamps


def save_summary(rows, name, folder=REPORTS_DIR):
    """Save the summary table of one run: one row per engine (strategy, benchmark)"""
    summary_dir = folder/"summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    path = summary_dir/f"{name}_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)                # a list of dicts -> one row per dict
    return path


def finish_figure(fig, cfg, name, folder=REPORTS_DIR, dates=True):
    """Tilt dates (if any); if not showing on screen, save to reports/figures/ and close"""
    if dates:
        fig.autofmt_xdate()
    if cfg["plot"]["show"]:
        return                                                  # the stage calls plt.show() once at the end
    figures_dir = folder/"figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir/f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)                                              # free memory, since nothing will show it
    print("Saved", path)


def save_sweep(table, name, folder=REPORTS_DIR):
    """Save one matrix of the search: one row per model"""
    sweeps_dir = folder/"sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    path = sweeps_dir/f"{name}.csv"
    table.to_csv(path, index=False)
    return path


def load_sweep(name, folder=REPORTS_DIR):
    """Read back one matrix saved by save_sweep"""
    return pd.read_csv(folder/"sweeps"/f"{name}.csv")


FINAL_DIR = REPORTS_DIR/"final"


def save_final_csv(table, name, subfolder=""):
    """Save one table of the final stage to reports/final/<subfolder>/<name>.csv"""
    folder = FINAL_DIR/subfolder                                # subfolder "" -> reports/final itself
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{name}.csv"
    pd.DataFrame(table).to_csv(path, index=False)               # a list of dicts or a DataFrame
    print("Saved", path)
    return path


def save_final_figure(fig, cfg, name, subfolder=""):
    """Tilt dates; if not showing on screen, save to reports/final/<subfolder>/<name>.png and close"""
    fig.autofmt_xdate()
    if cfg["plot"]["show"]:
        return                                                  # the stage calls plt.show() once at the end
    folder = FINAL_DIR/subfolder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)
"""Stage: final result, Case 1: every model in cfg["final"], net Sharpe on train and everything on test"""
import matplotlib.pyplot as plt

from costs import CostModel
from data_loader import load_prices
from engine import run_backtest
from metrics import summarize
from plotting.equity import plot_drawdown, plot_equity
from plotting.style import apply_style
from save import finish_figure, save_summary
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    apply_style()
    cost_rate = CostModel(**cfg["costs"]).rate
    train_start, train_end = cfg["periods"]["train"]
    test_start, test_end = cfg["periods"]["test"]

    #2: Run every model
    rows = []
    results = {}

    for model in cfg["final"]:
        params = dict(model)

        label = params.pop("label")
        name = params.pop("strategy")
        data_frequency = params.pop("data_frequency")
        strategy = STRATEGIES[name](**params)

        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})
        signal = strategy.generate_signals(prices)
        train = run_backtest(prices.loc[train_start:train_end], signal.loc[train_start:train_end], cost_rate)
        test = run_backtest(prices.loc[test_start:test_end], signal.loc[test_start:test_end], cost_rate)

        row = {"model": label, "data_frequency": data_frequency,
               "sharpe_net_train": summarize(train)["sharpe_net"], **summarize(test)}
        rows.append(row)
        results[label] = test
        print(f"{label} ({data_frequency}): net Sharpe train {row['sharpe_net_train']:.2f}, test {row['sharpe_net']:.2f} | "
              f"cum gross {row['cum_gross']:.1%}, net {row['cum_net']:.1%} | max DD net {row['max_dd_net']:.1%} | "
              f"round trips {row['round_trips']} | invested {row['time_invested']:.0%}")
    
    print("Saved", save_summary(rows, "final_case1"))

    #3: Equity and drawdown on test for each chosen model
    benchmark = results["Buy & Hold"]
    for model in cfg["final"]:
        if "chosen" not in model["label"]:
            continue

        fig, (ax_eq, ax_dd) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
        ax_eq.set_title(f"{model['label']} ({model['data_frequency']}), {test_start} to {test_end}: equity")

        plot_equity(ax_eq, results[model["label"]], benchmark)
        plot_drawdown(ax_dd, results[model["label"]], benchmark)

        fig.supxlabel("Time (UTC)")
        finish_figure(fig, cfg, f"final_{model['strategy']}_{model['data_frequency']}_test_equity")

    #4: Show figures
    if cfg["plot"]["show"]:
        plt.show()
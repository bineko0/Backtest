"""Stage: trade the live chunk of every round, join them, and compare with Buy&Hold"""
from compare import buy_and_hold, compare_rows
from costs import CostModel
from data_loader import load_prices
from live import join_live, live_round
from rolling import make_chunks, make_rounds
from save import load_rolling_rows, save_equity, save_rolling_rows
from strategies import STRATEGIES


def run(cfg):
    #1: Set up
    rolling, sweep = cfg["rolling"], cfg["sweep"]
    names = [name for name in STRATEGIES if name in sweep]                  # names = ["sma", "rsi"]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate
    summary = []

    #2: For each data_frequency
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})       # full history
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        rounds = make_rounds(len(chunks))

        #3: Buy&Hold from first live bar to last bar
        live_start, live_end = chunks[rounds[0]["live"] - 1][0], chunks[-1][1]
        benchmark = buy_and_hold(prices, live_start, live_end, cost_rate)
        save_equity(benchmark, f"buy_and_hold_{data_frequency}")
        spans = {"live": (live_start, live_end), "compare": rolling["compare"]}

        #4: For each strategy, trade every round
        for name in names:
            walk = f"{name}_{data_frequency}"
            portfolio = load_rolling_rows(f"portfolio_{walk}")
            parts, rows = [], []
            for round_ in rounds:
                part, row = live_round(portfolio[portfolio["round"] == round_["round"]], round_, chunks,
                                       prices, STRATEGIES[name], list(sweep[name]), cost_rate)
                parts.append(part)
                rows.append(row)


            #5: Join, compare, save
            live = join_live(parts)
            compared = compare_rows(walk, live, benchmark, spans)
            summary += compared
            save_rolling_rows(rows, f"live_{walk}")
            save_equity(live, walk)

            traded = sum(row["n_models"] > 0 for row in rows)
            print(f"{walk}: traded {traded}/{len(rounds)} rounds, live net Sharpe {compared[0]['sharpe_net']:.2f}"
                f" (Buy & Hold {compared[1]['sharpe_net']:.2f})")

    #6: One summary table for all walk-forwards
    print("Saved", save_rolling_rows(summary, "live_summary"))
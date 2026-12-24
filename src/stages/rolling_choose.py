"""Stage: for each walk-forward, choose a set on each round's IS chunk and check it on OOS"""
import time

from costs import CostModel
from data_loader import load_prices
from rolling import make_chunks, make_rounds
from run import run_round
from save import load_rolling_csv, save_rolling_rows
from strategies import RSIStrategy, SMACrossover

MODEL_CLASSES = {"sma": SMACrossover, "rsi":RSIStrategy}

def run(cfg):
    #1: Set up
    rolling = cfg["rolling"]
    start, end = rolling["period"]
    cost_rate = CostModel(**cfg["costs"]).rate

    #2: For each timeframe 
    for data_frequency in rolling["data_frequency"]:
        prices = load_prices(**{**cfg["data"], "data_frequency": data_frequency})
        chunks = make_chunks(prices.loc[start:end].index, rolling["chunk_size"])
        rounds = make_rounds(len(chunks))
        min_round_trips = rolling["min_round_trips"][data_frequency]

        #3: For each strategy
        for name, model_class in MODEL_CLASSES.items():
            table = load_rolling_csv(f"{name}_{data_frequency}")
            if table["chunk"].max() != len(chunks):
                raise ValueError(f"{name}_{data_frequency}: table has {table['chunk'].max()} chunks, "
                                 f"setting.yaml gives {len(chunks)}. Rerun rolling_sweep")
            print(f"{name} {data_frequency}: {len(rounds)} rounds...")
            began = time.perf_counter()

            choices, sets = [], []
            for round_ in rounds:
                row, set_rows = run_round(table, round_, chunks, prices, model_class, cfg["sweep"][name],
                                          cost_rate, rolling, min_round_trips)
                choices.append(row)
                sets.extend(set_rows)                   # ~5 models

            save_rolling_rows(choices, f"choices_{name}_{data_frequency}")
            path = save_rolling_rows(sets, f"sets_{name}_{data_frequency}")
            n_passed = sum(row["passed"] for row in choices)

            print(f"  {n_passed} of {len(rounds)} passed in {time.perf_counter() - began:.0f}s, saved in {path.parent}")
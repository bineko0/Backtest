"""Run one or more stages of the backtest.

    python main.py data
    python main.py backtest
    python main.py plot
    python main.py all (for three stages above)
    python main.py backtest --set strategy=rsi --set engine.shift=0
    python main.py rolling_sweep
    python main.py rolling_choose
    python main.py rolling_plot
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))      #put src/ first in search list

from config import load_config
from stages import data, backtest, plot, rolling_sweep, rolling_choose, rolling_plot

STAGES = {
    "data": data.run,
    "backtest": backtest.run,
    "plot": plot.run,
    "rolling_sweep": rolling_sweep.run,
    "rolling_choose": rolling_choose.run,
    "rolling_plot": rolling_plot.run,
}
ALL = ["data", "backtest", "plot"]
def main():
    parser = argparse.ArgumentParser(description="Run stages of the backtest")
    parser.add_argument("stages", nargs="+", choices=[*STAGES, "all"])
    parser.add_argument("--set", dest="overrides", action="append", default=[],metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(overrides=args.overrides)
    names = ALL if "all" in args.stages else args.stages
    for name in names:
        print(f"=== {name}")
        STAGES[name](cfg)                       # call function data(cfg), backtest(cfg), plot(cfg)

if __name__ == "__main__":
    main()
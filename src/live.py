"""Trade each round's live chunk (portfolio or cash) and join the live chunks"""

import pandas as pd

from metrics import daily_returns, sharpe
from portfolio import trade_portfolio

# The columns combine() makes, in the same order, so cash and traded chunks can be joined.
LIVE_COLUMNS = ["equity_gross", "equity_net", "position", "turnover", "gross", "net", "entries"]


def cash(index):
    """Stay in cash on these bars: no position, no trade, no return, equity flat at 1"""
    result = pd.DataFrame(0.0, index=index, columns=LIVE_COLUMNS)
    result[["equity_gross", "equity_net"]] = 1.0
    return result

    #   cash(index) with 3 bars:
    #                equity_gross  equity_net  position  turnover  gross  net  entries
    #   bar 1             1.0         1.0        0.0       0.0     0.0   0.0    0.0
    #   bar 2             1.0         1.0        0.0       0.0     0.0   0.0    0.0
    #   bar 3             1.0         1.0        0.0       0.0     0.0   0.0    0.0


def restart_equity(result):
    """Equity admit previous result"""
    result = result.copy()
    for kind in ["gross", "net"]:
        result[f"equity_{kind}"] = (1 + result[kind]).cumprod()         
    return result


def join_live(parts):
    """The live chunks, in order, as one result with one equity curve"""
    return restart_equity(pd.concat(parts))


def live_round(rows, round_, chunks, prices, model_class, params, cost_rate):
    """One round's live chunk, traded or in cash"""
    oos_start, oos_end = chunks[round_["oos"] - 1]              # chunk numbers start at 1, list positions at 0
    start, end = chunks[round_["live"] - 1]

    if rows.empty:                                              # no winner on OOS: stay in cash
        part = cash(prices.loc[start:end].index)
        oos = part 
    else:
        part = trade_portfolio(rows, model_class, params, prices, start, end, cost_rate)
        oos = trade_portfolio(rows, model_class, params, prices, oos_start, oos_end, cost_rate)

    return part, {
        "round": round_["round"], "live_start": start, "live_end": end, "n_models": len(rows),
        "oos_sharpe": sharpe(daily_returns(oos["equity_net"])),
        "live_sharpe": sharpe(daily_returns(part["equity_net"])),
        "round_trips": int(part["entries"].sum()),
    }
    # part = table (barly) of result of whole portfolio
    # one row in4 = {"round": 1, "live_start": 2020-07-19, "live_end": 2020-10-26,
    #               "n_models": 2, "oos_sharpe": -4.22, "live_sharpe": -1.27, "round_trips": 3}
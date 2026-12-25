"""Trade each round's live chunk (portfolio or cash) and join the live chunks"""

import pandas as pd

# Columns of a traded set: combine() makes the first six, trade_set() adds "entries"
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
"""Compare the joined live result with Buy & Hold on the same dates"""

from live import restart_equity
from metrics import summarize
from portfolio import run_on_chunk
from strategies import BuyAndHold


def buy_and_hold(prices, start, end, cost_rate):
    """Buy & Hold over the whole live span, with the same costs"""
    return run_on_chunk(BuyAndHold(), prices, start, end, cost_rate)


def cut_dates(result, start, end):                                              #           Original equity       After cut
    """Only these dates, with the equity starting at 1 again"""                 # bar 3         1.21                1.10
    return restart_equity(result.loc[start:end])                                # bar 4         1.331               1.21


def summarize_portfolio(result):
    """summarize, but round trips are counted per model: a portfolio's turnover is a share of the money"""
    row = summarize(result)
    del row["buys_sells"]
    row["round_trips"] = int(result["entries"].sum())
    return row


def compare_rows(walk, live, benchmark, spans):
    """For each span: one row for the portfolio, one for Buy & Hold, both cut to the same dates"""
    rows = []
    for span, (start, end) in spans.items():
        for run, result, summary in [("portfolio", live, summarize_portfolio),
                                     ("buy_and_hold", benchmark, summarize)]:
            cut = cut_dates(result, start, end)
            rows.append({"walk": walk, "span": span, "run": run,
                         "start": cut.index[0], "end": cut.index[-1], **summary(cut)})
    return rows
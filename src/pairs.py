"""Choose the live pair from OOS: a leader and its least correlated partner in each winning cluster"""

from functools import partial

import pandas as pd

from portfolio import daily_net_returns
from sweep import run_parallel

PAIR_COLUMNS = ["parent", "sub", "role", "oos_sharpe", "oos_vol", "corr", "weight"]

def pick_leader(members):
    """The index of model with highest OOS net Sharpe"""
    return members["oos_sharpe"].idxmax()


def pick_partner(returns, leader):
    """The column whose daily returns have the lowest correlation with the leader's"""
    return returns.corrwith(returns[leader]).drop(leader).idxmin()


def inverse_vol_weights(returns):
    """One weight per column, proportional to 1 / std, adding up to 1"""
    inverse = 1 / returns.std()
    return inverse / inverse.sum()


def make_portfolio(members, subclusters, prices, start, end, model_class, params, cost_rate, n_jobs):
    """One round's portfolio: two rows (leader, partner) per winning subcluster"""
    #1: Only winning subclusters; none = empty table = cash
    win_subclusters = subclusters[subclusters["won"].astype(bool)]
    if win_subclusters.empty:
        return pd.DataFrame(columns=[*params, *PAIR_COLUMNS])
    
    #2: Candidates = models in winning subclusters 
    win_mems = members.merge(win_subclusters[["parent","sub"]],on=["parent","sub"])
    candidates = win_mems[win_mems["oos_sharpe"]>0]

    #3: Rerun candidates on OOS with close costs
    job = partial(daily_net_returns, prices=prices, start=start, end=end, cost_rate=cost_rate)
    models = [model_class(**row) for row in candidates[params].to_dict("records")]
    returns = pd.concat(run_parallel(job, models, n_jobs), axis=1, keys=candidates.index)

    #4: For each winning subcluster: leader, partner, their weight
    pairs = []
    for (parent, sub), cluster in candidates.groupby(["parent", "sub"]):
        leader = pick_leader(cluster)
        partner = pick_partner(returns[cluster.index], leader)
        pair = returns[[leader, partner]]
        pairs.append(cluster.loc[[leader, partner], [*params, "oos_sharpe"]].assign(
            parent=parent, sub=sub, role=["leader", "partner"],
            oos_vol=pair.std(), corr=pair.corrwith(pair[leader]),
            weight=inverse_vol_weights(pair) / len(win_subclusters)))

    return pd.concat(pairs)[[*params, *PAIR_COLUMNS]]
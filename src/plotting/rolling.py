"""Charts of the walk-forward choices: one point per round"""
from matplotlib.ticker import MaxNLocator
import numpy as np

def plot_decay(ax, choices):                            # check profit params through rounds
    """IS and OOS net Sharpe of each round's set. Grey = cash (no stable cluster), red x = failed the OOS check"""
    for r in choices.loc[choices["is_sharpe"].isna(), "round"]:                                 # colllect NaN column. e.x. round 2 (IS: no stable cluster)
        ax.axvspan(r - 0.5, r + 0.5, color="grey", alpha=0.15, linewidth=0)                     # color grey for column [1.5, 2.5]
    
    ax.plot(choices["round"], choices["is_sharpe"], "o-", color="deepskyblue", label="IS")      # NaN breaks the line
    ax.plot(choices["round"], choices["oos_sharpe"], "o-", color="orange", label="OOS")         # o- draw circle, connect by line
    
    failed = choices[choices["is_sharpe"].notna() & ~choices["passed"]]                         # fail at OOS
    ax.scatter(failed["round"], failed["oos_sharpe"], marker="x", s=100, color="red",           # color red X
               zorder=3,label="Failed the OOS check")
    
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)

    ax.set(xlabel="Round", ylabel="Net Sharpe of the set", xlim=(0.5, choices["round"].max() + 0.5))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))                                       # rounds are whole numbers
    ax.legend(facecolor="black", labelcolor="white")


def plot_set_params(axes, choices, sets, ranges):       # check params stable through rounds
    """One panel per parameter: the set's models (dots) and the cluster's centre (ring) against round"""
    for ax, (p, (first, last, _)) in zip(axes, ranges.items()):                                 # axis ax0 "fast"   axis ax1 "slow"
        ax.scatter(sets["round"], sets[p], s=15, color="deepskyblue", alpha=0.7, label="Models of the set")
        ax.scatter(choices["round"], choices[f"centre_{p}"], s=120, facecolor="none", edgecolor="orange",
                   linewidth=1.5, label="Centre of the cluster")
        ax.set(ylabel=p, ylim=(first, last), xlim=(0.5, choices["round"].max() + 0.5))          # every round, cash too

    axes[0].legend(facecolor="black", labelcolor="white")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))         # sharex: one axis sets all panels


def plot_chosen_k(ax, choices, k_range):                # check chosen k stable through rounds
    """k through round round. Filled = a set was chosen, ring = no stable cluster, x = no k"""
    first, last = k_range
    has_set = choices["is_sharpe"].notna()
    no_k = choices["k"].isna()
    stuck = ~has_set & ~no_k                                            # had a k, but no cluster passed the gate
    
    ax.scatter(choices.loc[has_set, "round"], choices.loc[has_set, "k"], s=50, color="orange", label="Set chosen")
    ax.scatter(choices.loc[stuck, "round"], choices.loc[stuck, "k"], s=50, facecolor="none", edgecolor="orange",
               label="No stable cluster: cash")
    ax.scatter(choices.loc[no_k, "round"], [first - 1] * no_k.sum(), marker="x", s=50, color="red",
               label="No k reached the threshold: cash")                # drawn just below the smallest k
    
    ax.set(ylabel="k", ylim=(first - 1.5, last + 0.5), yticks=range(first, last + 1))
    ax.legend(facecolor="black", labelcolor="white", fontsize=8, loc="upper left")


def plot_blocks(ax, choices):                               # check sharpe stable in time (4 block b1, b2, b3, b4)
    """Net Sharpe of the chosen cluster in each IS block: one column per round, empty = cash"""
    values = choices.filter(like="sharpe_net_b").to_numpy().T           # one row per block, one column per round
    n_blocks, n_rounds = values.shape
    limit = np.nanmax(np.abs(values))                                   # 0 is white: same distance up and down
    
    image = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto",
                      extent=(0.5, n_rounds + 0.5, n_blocks + 0.5, 0.5))   # cell centres on round 1.., block 1..
    
    for (b, r), v in np.ndenumerate(values):                             # write each value in its cell
        if not np.isnan(v):
            ax.text(r + 1, b + 1, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > limit / 2 else "black")   # light text on dark cells
    ax.set(xlabel="Round", ylabel="IS block", yticks=range(1, n_blocks + 1))
    ax.grid(False)                                                      # grid lines would cut through the cells
    return image


def plot_clusters(ax, view, x, y):                          # at one chunk, is it good cluster? axis (fast vs slow) => cluster point
    """Top models of one IS chunk coloured by k-means cluster; chosen cluster ringed, the set's models as stars"""
    ax.scatter(view[x], view[y], c=view["cluster"], cmap="tab10", vmin=0, vmax=9, s=12, alpha=0.8)          
    chosen = view[view["chosen"]]
    ax.scatter(chosen[x], chosen[y], s=45, facecolor="none", edgecolor="white", linewidth=0.6, label="Chosen cluster")
    picked = view[view["in_set"]]
    ax.scatter(picked[x], picked[y], marker="*", s=250, color="yellow", edgecolor="black", zorder=3,
               label="Models of the set")
    ax.set(xlabel=x, ylabel=y)
    if not picked.empty:                                                # cash round: nothing to explain
        ax.legend(facecolor="black", labelcolor="white", fontsize=8)


def plot_strength(ax, strength, threshold, k):              # ps vs k
    """Prediction strength against k, the threshold line, and the chosen k (the largest k on or above it)"""
    ax.plot(strength.index, strength.values, "o-", color="deepskyblue")
    ax.axhline(threshold, color="red", linestyle="--", linewidth=0.8, label=f"Threshold {threshold}")
    if not np.isnan(k):                                                 # NaN = no k reached the line: cash
        ax.scatter(k, strength[int(k)], s=200, facecolor="none", edgecolor="orange", linewidth=2,
                   zorder=3, label=f"Chosen k = {k:.0f}")
    ax.set(xlabel="k", ylabel="Prediction strength", ylim=(0, 1.05))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(facecolor="black", labelcolor="white", fontsize=8)
"""Score every model by its window of neighbours, then choose the best one"""
import numpy as np
import pandas as pd


#            slow: 10    11    12    13    14
# fast 2:         0.8   0.8   0.8   0.0   1.5
# fast 3:         0.9   0.9   0.9   2.7   1.5
# fast 4:         1.0   1.0   1.0   0.0   NaN


def cluster_scores(matrix, window):
    """Average and std of the window around each model (NaN = window not full)"""
    shape = [2 * step + 1 for step in window]           # [1, 1] -> [3, 3] the full shape around center
    axes = tuple(range(-len(shape),0))                  # 2D: (-2, -1)      3D: (-3, -2, -1)
    windows = np.lib.stride_tricks.sliding_window_view(matrix, shape) 
    
    # position [0,0]          position [0,1]          position [0,2]    here new matrix is only row 0
    # 0.8 0.8 0.8             0.8 0.8 0.0             0.8 0.0 1.5
    # 0.9 0.9 0.9             0.9 0.9 2.7             0.9 2.7 1.5
    # 1.0 1.0 1.0             1.0 1.0 0.0             1.0 0.0 NaN
    # windows.shape = (1 row, 3 column, 3 cell, 3 cell)


    middle = tuple(slice(steps,size - steps) for steps, size in zip(window, matrix.shape))
    # middle = (rows = slice(1,2), column = slice(1,4))

    average = np.full(matrix.shape, np.nan)
    std = np.full(matrix.shape, np.nan)
    # start with "no score"

    average[middle] = windows.mean(axis = axes)         
    std[middle] = windows.std(axis=axes)

    return average, std


def score_models(table, params, window):
    """Add the columns average, std and score to a sweep table"""
    values = [sorted(table[param].unique()) for param in params]
    # list different values that appear         [ [2,3,4], [10,11,12,13,14] ]

    grid = pd.MultiIndex.from_product(values, names=params)         # make every combination of values
    sharpes = table.set_index(params)["sharpe_net"].reindex(grid)   # label each row by (fast, slow), keeps Sharpe column, put rows in grid order
    matrix = sharpes.to_numpy().reshape([len(v) for v in values])   # reshape: give 15 numbers as one long list => fold the list into 3 rows of 5

    average, std = cluster_scores(matrix, window)
    scores = pd.DataFrame({"average": average.ravel(), "std": std.ravel()}, index = grid)       # ravel() unfold 3x5 into list of 15, labels each value with (fast, slow)
    scores["score"] = scores["average"] - scores["std"]             # rule to calculate average - std

    return table.join(scores, on=params)
    #    fast  slow  sharpe_net  average     std   score
    # 5     3    10         0.9      NaN     NaN     NaN
    # 6     3    11         0.9      0.9  0.0816  0.8184
    # 7     3    12         0.9      0.9  0.7379  0.1621
    # 8     3    13         2.7      NaN     NaN     NaN


def choose_model(tables):
    """The model with the highest score over all timeframes"""
    labelled = [table.assign(data_frequency=data_frequency) for data_frequency, table in tables.items()]        # add data_freq to list of all 5 tables (to compare across data_freq)    
    models = pd.concat(labelled, ignore_index=True)                 # number the rows
    return models.loc[models["score"].idxmax()]                     # pick row with highest score     

    # [fast = 3, slow = 11, score = 0.81835, data_frequency = 1h]
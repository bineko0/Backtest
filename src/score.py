"""Score every model by its window of neighbours, then choose the best one"""
import numpy as np
import pandas as pd


def cluster_scores(matrix, window):
    """Average and std of the window around each model (NaN = window not full)"""
    shape = [2 * step + 1 for step in window]           # [1, 1] -> [3, 3] the full shape around center
    axes = tuple(range(-len(shape),0))                  # 2D: (-2, -1)      3D: (-3, -2, -1)
    windows = np.lib.stride_tricks.sliding_window_view(matrix, shape) 
    (continue)
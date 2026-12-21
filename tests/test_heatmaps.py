import numpy as np
import pandas as pd

from plotting.heatmaps import color_limit


def test_color_limit_is_best_sharpe_of_all_tables():
    first = pd.DataFrame({"sharpe_net": [-6.0, 1.2, np.nan]})
    second = pd.DataFrame({"sharpe_net": [-2.0, 0.8]})
    assert color_limit([first, second]) == 1.2                  # not 6.0, and NaN is skipped


def test_color_limit_is_1_when_every_model_loses():
    assert color_limit([pd.DataFrame({"sharpe_net": [-2.0, -0.5]})]) == 1
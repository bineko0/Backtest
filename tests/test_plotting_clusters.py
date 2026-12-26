import pandas as pd

from plotting.clusters import cut_period, map_panels


def test_map_panels_spreads_4_periods_over_those_present():
    members = pd.DataFrame({"period": [2, 2, 3, 4, 5, 6, 7, 8, 9]})
    panels = map_panels(members, "rsi")
    assert panels == [("buy_below", "sell_above", period) for period in [2, 4, 7, 9]]


def test_map_panels_draws_each_period_once_when_there_are_fewer_than_4():
    panels = map_panels(pd.DataFrame({"period": [5, 6, 6]}), "rsi")
    assert [period for _, _, period in panels] == [5, 6]


def test_sma_has_one_panel_with_every_model():
    members = pd.DataFrame({"fast": [10, 20], "slow": [50, 60]})
    assert map_panels(members, "sma") == [("slow", "fast", None)]
    assert len(cut_period(members, None)) == 2
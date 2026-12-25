import pytest

from config import load_config, apply_override


def test_load_config_has_main_sections():
    cfg = load_config()
    for key in ["data", "sma", "rsi", "costs", "periods"]:
        assert key in cfg


def test_override_value_becomes_int():
    cfg = {"engine": {"shift": 1}}
    apply_override(cfg, "engine.shift=0")
    assert cfg["engine"]["shift"] == 0
    assert isinstance(cfg["engine"]["shift"], int)            # 0, not the string "0"


def test_override_changes_only_that_key():
    cfg = {"rsi": {"period": 14, "buy_below": 30, "sell_above": 70}}
    apply_override(cfg, "rsi.period=21")
    assert cfg == {"rsi": {"period": 21, "buy_below": 30, "sell_above": 70}}


def test_override_without_equals_raises():
    cfg = {"engine": {"shift": 1}}
    with pytest.raises(ValueError):                           # passes only if the line below raises ValueError
        apply_override(cfg, "engine.shift")


OLD_KEYS = {"top_share", "n_blocks", "n_models", "min_avg_corr", "oos_min_sharpe", "oos_min_ratio"}


def test_rolling_block_is_valid():
    r = load_config()["rolling"]                                  # KeyError here = block missing
    for tf in r["data_frequency"]:
        assert tf in r["min_round_trips"]                         # every timeframe has its own minimum
    low, high = r["sharpe_scale"]
    assert 0 <= low < high <= 1                                   # two quantiles, in order
    assert r["k_range"][0] >= 2                                   # k = 1 always "agrees", so it is not tried
    assert 0 < r["ps_threshold"] <= 1                             # prediction strength is a share
    assert r["min_cluster_size"] >= 2                             # a leader and a partner need 2 models
    assert r["max_chosen"] >= 1
    assert 0 < r["max_drop"] < 1                                  # a share of median IS, not a Sharpe
    assert not OLD_KEYS & set(r)                                  # no key is in both: the old rules are gone
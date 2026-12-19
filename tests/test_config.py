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
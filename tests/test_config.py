import pytest

from config import load_config, apply_override
from save import load_sweep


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


def test_final_block_matches_chosen_models():
    final = load_config()["final"]
    models = {model["label"]: model for model in final}          # label -> model, to look each one up by name
    assert list(models) == ["SMA, chosen", "SMA 20/50",
                            "RSI, chosen", "RSI 14/30/70", "Buy & Hold"]        # same rows, same order as PLAN.md

    sma = load_sweep("chosen_sma").iloc[0]                       # the row the choose stage saved
    rsi = load_sweep("chosen_rsi").iloc[0]
    
    assert [models["SMA, chosen"][k] for k in ["fast", "slow"]] == [sma["fast"], sma["slow"]]
    assert ([models["RSI, chosen"][k] for k in ["period", "buy_below", "sell_above"]]
            == [rsi["period"], rsi["buy_below"], rsi["sell_above"]])

    for model in final:                                          # classic models use the chosen model's timeframe
        if model["strategy"] == "sma":
            assert model["data_frequency"] == sma["data_frequency"]
        if model["strategy"] == "rsi":
            assert model["data_frequency"] == rsi["data_frequency"]
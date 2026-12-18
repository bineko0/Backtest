import pytest

from costs import CostModel

def test_default_rate_is_15_bps():
    assert CostModel().rate == pytest.approx(0.0015)            # default: fee_bps = 10, half_spread_bps = 1, slippage_bps = 4  => 15 bps

def test_zero_costs_give_zero_rate():
    assert CostModel(0,0,0).rate == 0

def test_rate_changes_with_fee():
    assert CostModel(fee_bps=5).rate == pytest.approx(0.0010)   # now: fee_bps = 5, half_spread_bps = 1, slippage_bps = 4  => 10 bps

def test_error_when_negative_cost():
    with pytest.raises(ValueError):                             # passes only if the block below raises ValueError
        CostModel(fee_bps=-1)
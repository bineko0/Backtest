"""One cost rate per side: fee + half-spread + slippage"""

class CostModel:
    """Trading cost per side, in basis points bps = 0.01%"""

    def __init__(self, fee_bps=10, half_spread_bps = 1, slippage_bps = 4):
        if fee_bps < 0 or half_spread_bps < 0 or slippage_bps < 0:
            raise ValueError("Costs cannot be negative")
        # store 3 values on self
        self.fee_bps = fee_bps
        self.half_spread_bps = half_spread_bps
        self.slippage_bps = slippage_bps
    
    @property
    def rate(self):
        # return total per-side costs as fraction (0.0015 for defaults)
        return (self.fee_bps + self.half_spread_bps + self.slippage_bps) / 10000
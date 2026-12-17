import pandas as pd

from strategies import BuyAndHold, SMACrossover

def make_price(closes):
    dates = pd.date_range("2020-01-01", periods=len(closes), tz="UTC",name="Date")
    return pd.DataFrame({"Close":closes}, index=dates)

def test_buy_and_hold_is_always_1():
    prices = make_price([10,5,2])                   
    signal = BuyAndHold().generate_signals(prices)              #Buy & Hold: bought on day 1 and never selling
    assert signal.tolist() == [1,1,1]
    assert signal.index.equals(prices.index)

def test_sma_matches_hand_example():
    prices = make_price([10.0,11.0,12.0,11.0,9.0,8.0,10.0,13.0])
    signal = SMACrossover(fast=2,slow=3).generate_signals(prices)
    assert signal.tolist() == [0,0,1,1,0,0,0,1]                 #Hand-calculate
    assert signal.index.equals(prices.index)

def test_sma_default_first_49_days_are_0():
    prices = make_price([float(p) for p in range (100,160)])    #60 rising prices
    signal = SMACrossover().generate_signals(prices)            #default SMACrossover 20, 50
    assert signal.iloc[:49].tolist() == [0]*49
    assert signal.iloc[49] == 1
import pytest
import pandas as pd

from strategies import BuyAndHold, RSIStrategy, SMACrossover
from data_loader import load_prices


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

def test_sma_no_lookahead():
    prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", "1h")
    strategy = SMACrossover()
    full = strategy.generate_signals(prices)
    cut = strategy.generate_signals(prices.iloc[:500])
    assert cut.equals(full.iloc[:500])


def test_rsi_matches_hand_example():
    prices = make_price([50.0,48.0,49.0,45.0,44.0,47.0,52.0])
    signal = RSIStrategy(period=3).generate_signals(prices)     #default buy_below=30, sell_above=70
    #Hand RSI (bars 3-6): 14.3, 11.8, 50.8, 76.7 -> buy, hold, keep holding (30-70), sell
    assert signal.tolist() == [0,0,0,1,1,1,0]                   #Hand-calculate
    assert signal.index.equals(prices.index)

def test_rsi_first_period_bars_are_nan_and_rest_between_0_and_100():
    prices = make_price([50.0,48.0,49.0,45.0,44.0,47.0,52.0])
    rsi = RSIStrategy(period=3).compute_rsi(prices)
    assert rsi.iloc[:3].isna().all()                            #needs 3 changes, i.e. 4 closes
    assert rsi.iloc[3:].between(0,100).all()

def test_rsi_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        RSIStrategy(buy_below=70, sell_above=30)

def test_rsi_no_lookahead():
    prices = load_prices("BTCUSDT", "2018-01-01", "2024-12-31", "1h")
    strategy = RSIStrategy()
    full = strategy.generate_signals(prices)
    cut = strategy.generate_signals(prices.iloc[:500])
    assert cut.equals(full.iloc[:500])
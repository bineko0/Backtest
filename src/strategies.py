from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """Turn prices into a signal: 1 = hold, 0 = stay out"""
    @abstractmethod
    def generate_signals(self, prices):
        """Return 0 or 1 for each time interval t, decided after that time interval t"""   
        #i.e. signal decided after candle t; later used for candle t+1


class BuyAndHold(Strategy):
    """Always hold."""
    
    def generate_signals(self, prices):                     #admit the above template
        return pd.Series(1, index=prices.index)


class SMACrossover(Strategy):
    """Hold while the fast average is above the slow average"""

    def __init__(self,fast=20,slow=50):
        self.fast = fast 
        self.slow = slow

    def generate_signals(self, prices):
        close = prices["Close"]                             #return column of close price
        sma_fast = close.rolling(self.fast).mean()
        sma_slow = close.rolling(self.slow).mean()
        return (sma_fast > sma_slow).astype(int)            #NaN give False => handling first 49 days
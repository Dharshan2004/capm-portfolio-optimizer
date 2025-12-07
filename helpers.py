from typing import List
import yfinance as yf
from datetime import datetime
import pandas as pd
import numpy as np

# Helper function to get stock data from Yahoo Finance
def get_stock_data(tickers: List[str], start_date: datetime, end_date: datetime) -> pd.DataFrame:
    data = yf.download(tickers, start=start_date, end=end_date)
    return data

# Helper function to calculate daily log returns
def calculate_daily_log_returns(data: pd.DataFrame) -> pd.DataFrame:
    if isinstance(data.columns, pd.MultiIndex):
        close = data['Close'] if 'Close' in data.columns.levels[0] else data.iloc[:, 0]
    else:
        close = data['Close'] if 'Close' in data.columns else data
    
    log_returns = np.log(close / close.shift(1))
    return log_returns.dropna()

# Helper function to calculate weekly log returns
def calculate_weekly_log_returns(data: pd.DataFrame) -> pd.DataFrame:
    return calculate_daily_log_returns(data).resample('W').last()

# Helper function to calculate cumulative log returns
def calculate_cumulative_log_returns(data: pd.DataFrame) -> pd.DataFrame:
    return np.cumsum(calculate_daily_log_returns(data))
from typing import List
import yfinance as yf
from datetime import datetime, timedelta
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

# Helper function to get risk free rate from Yahoo Finance
def get_risk_free_rate(start_date: datetime = datetime.now() - timedelta(days=365), end_date: datetime = datetime.now()) -> float:
    risk_free_rate = yf.download('^TNX', start=start_date, end=end_date)
    # Get the latest closing yield (in percent)
    latest_annual_yield_pct = risk_free_rate['Close'].iloc[-1]
    # Ensure it's a scalar float (handle case where it might be a Series)
    if isinstance(latest_annual_yield_pct, pd.Series):
        latest_annual_yield_pct = latest_annual_yield_pct.iloc[0]
    latest_annual_yield_pct = float(latest_annual_yield_pct)
    # Convert percent to decimal to get a yearly risk-free rate
    yearly_risk_free_rate = latest_annual_yield_pct / 100
    return yearly_risk_free_rate

def calculate_sigma(stock_returns: pd.DataFrame) -> np.array:
    daily_cov = stock_returns.cov()
    sigma = daily_cov * 252
    return sigma.values
from helpers import get_stock_data, calculate_daily_log_returns, calculate_weekly_log_returns, calculate_cumulative_log_returns
import pandas as pd
import numpy as np
from typing import List, Tuple
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression

# Cleaning and formatting the data
def setup_data(tickers: List[str], start_date: datetime = datetime.now() - timedelta(days=365), end_date: datetime = datetime.now()) -> Tuple[pd.DataFrame, pd.DataFrame]:
    stock_data = get_stock_data(tickers, start_date, end_date)
    stock_returns = calculate_daily_log_returns(stock_data)
    market_data = get_stock_data(['^GSPC'], start_date, end_date)
    market_returns = calculate_daily_log_returns(market_data)
    
    # Align by index (dates) and drop NaN - this ensures same dates for both
    aligned_data = pd.concat([stock_returns, market_returns], axis=1, join='inner')
    aligned_data = aligned_data.dropna()

    # Extract stock and market returns using original column structure
    stock_returns_clean = aligned_data[stock_returns.columns]
    market_returns_clean = aligned_data[market_returns.columns]
    
    return stock_returns_clean, market_returns_clean

def model_regression(stock_returns: pd.DataFrame, market_returns: pd.DataFrame) -> dict:
    models = {}
    # Ensure market_returns is a 2D array as required by scikit-learn
    if isinstance(market_returns, pd.Series) or market_returns.shape[1] == 1:
        X = market_returns.values.reshape(-1, 1)
    else:
        X = market_returns.values
    for stock in stock_returns.columns:
        y = stock_returns[stock].values
        reg = LinearRegression()
        reg.fit(X, y)
        models[stock] = reg
    return models

def retrieve_betas(models: dict) -> np.array:
    return np.array([models[stock].coef_[0] for stock in models.keys()])
from scipy.optimize import minimize
from helpers import get_risk_free_rate
import pandas as pd
import numpy as np


def calculate_expected_return_vector(stock_returns: pd.DataFrame, betas: np.array) -> np.array:
    risk_free_rate = get_risk_free_rate()
    # Convert Series to numpy array to ensure proper broadcasting
    mean_returns = np.array(stock_returns.mean().values) * 252
    # Ensure betas and mean_returns have the same shape
    if len(betas) != len(mean_returns):
        raise ValueError(f"Shape mismatch: betas has {len(betas)} elements but stock_returns has {len(mean_returns)} columns")
    # Ensure risk_free_rate is a scalar float for proper broadcasting
    if isinstance(risk_free_rate, pd.Series):
        risk_free_rate = float(risk_free_rate.iloc[0])
    else:
        risk_free_rate = float(risk_free_rate)
    expected_returns = risk_free_rate + betas * (mean_returns - risk_free_rate)
    return expected_returns

def optimize_portfolio(stock_returns: pd.DataFrame, market_returns: pd.DataFrame) -> dict:
    # Initial weights are equal for all stocks
    initial_weights = np.array([0.25] * len(stock_returns.columns))
    bounds = tuple((0, 1) for _ in range(len(stock_returns.columns))) # Weights must be between 0 and 1



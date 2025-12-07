from scipy.optimize import minimize
from helpers import get_risk_free_rate, calculate_sigma
from regression import model_regression, retrieve_betas
import pandas as pd
import numpy as np


def negative_sharpe_ratio(weights: np.array, expected_returns: np.array, sigma: np.array, risk_free_rate: float) -> float:
    # Calculate portfolio return, variance, and standard deviation
    portfolio_return = np.dot(weights, expected_returns)
    portfolio_variance = np.dot(weights, np.dot(sigma, weights))
    portfolio_std = np.sqrt(portfolio_variance)
    sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_std

    # Return negative for minimization
    return -sharpe_ratio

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
    # Calculate betas using regression
    models = model_regression(stock_returns, market_returns)
    betas = retrieve_betas(models)
    # Calculate expected returns vector using betas
    expected_returns = calculate_expected_return_vector(stock_returns, betas)
    # Calculate covariance matrix
    sigma = calculate_sigma(stock_returns)
    # Get risk-free rate
    risk_free_rate = get_risk_free_rate()
    if isinstance(risk_free_rate, pd.Series):
        risk_free_rate = float(risk_free_rate.iloc[0])
    else:
        risk_free_rate = float(risk_free_rate)
    # Initial weights are equal for all stocks
    initial_weights = np.array([1.0 / len(stock_returns.columns)] * len(stock_returns.columns))
    bounds = tuple((0, 1) for _ in range(len(stock_returns.columns))) # Weights must be between 0 and 1
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1}) # Weights must sum to 1
    result = minimize(negative_sharpe_ratio, initial_weights, args=(expected_returns, sigma, risk_free_rate), bounds=bounds, constraints=constraints)
    return result.x


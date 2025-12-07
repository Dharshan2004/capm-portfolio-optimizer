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

def calculate_expected_return_vector(stock_returns: pd.DataFrame, betas: np.array, market_returns: pd.DataFrame) -> np.array:
    risk_free_rate = get_risk_free_rate()
    # Ensure risk_free_rate is a scalar float for proper broadcasting
    if isinstance(risk_free_rate, pd.Series):
        risk_free_rate = float(risk_free_rate.iloc[0])
    else:
        risk_free_rate = float(risk_free_rate)
    
    # Calculate expected market return (annualized)
    # Market returns should be a single column, get the mean
    if isinstance(market_returns, pd.Series):
        market_mean_return = market_returns.mean() * 252
    else:
        # If DataFrame, take the first column (should only be one column for market)
        market_mean_return = market_returns.iloc[:, 0].mean() * 252
    
    # CAPM formula: E[R_i] = R_f + β_i * (E[R_m] - R_f)
    # where E[R_m] is the expected market return
    market_risk_premium = market_mean_return - risk_free_rate
    expected_returns = risk_free_rate + betas * market_risk_premium
    
    return expected_returns

def optimize_portfolio(stock_returns: pd.DataFrame, market_returns: pd.DataFrame, 
                       verbose: bool = False, max_weight: float = None,
                       expected_returns: np.array = None, sigma: np.array = None, 
                       risk_free_rate: float = None) -> dict:
                       
    # Use provided values or calculate if not provided
    if expected_returns is None or sigma is None or risk_free_rate is None:
        models = model_regression(stock_returns, market_returns)
        betas = retrieve_betas(models)
        expected_returns = calculate_expected_return_vector(stock_returns, betas, market_returns)
        sigma = calculate_sigma(stock_returns)
        risk_free_rate = get_risk_free_rate()
        if isinstance(risk_free_rate, pd.Series):
            risk_free_rate = float(risk_free_rate.iloc[0])
        else:
            risk_free_rate = float(risk_free_rate)
    
    if verbose:
        print("\nExpected Returns (annualized):")
        for stock, er in zip(stock_returns.columns, expected_returns):
            print(f"  {stock}: {er:.2%}")
        print(f"\nRisk-free rate: {risk_free_rate:.2%}")
        print("\nIndividual Stock Sharpe Ratios:")
        for i, stock in enumerate(stock_returns.columns):
            stock_std = np.sqrt(sigma[i, i])
            stock_sharpe = (expected_returns[i] - risk_free_rate) / stock_std
            print(f"  {stock}: {stock_sharpe:.4f} (std: {stock_std:.2%})")
    
    # Initial weights are equal for all stocks
    initial_weights = np.array([1.0 / len(stock_returns.columns)] * len(stock_returns.columns))
    # Set bounds: if max_weight is specified, use it; otherwise allow up to 1.0
    if max_weight is not None:
        bounds = tuple((0, max_weight) for _ in range(len(stock_returns.columns)))
    else:
        bounds = tuple((0, 1) for _ in range(len(stock_returns.columns)))
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1}) # Weights must sum to 1
    result = minimize(negative_sharpe_ratio, initial_weights, args=(expected_returns, sigma, risk_free_rate), bounds=bounds, constraints=constraints, method='SLSQP')
    
    if verbose:
        print(f"\nOptimization success: {result.success}")
        if result.message:
            print(f"Message: {result.message}")
        optimal_sharpe = -result.fun
        portfolio_return = np.dot(result.x, expected_returns)
        portfolio_std = np.sqrt(np.dot(result.x, np.dot(sigma, result.x)))
        print(f"Optimal Sharpe Ratio: {optimal_sharpe:.4f}")
        print(f"Portfolio Expected Return: {portfolio_return:.2%}")
        print(f"Portfolio Standard Deviation: {portfolio_std:.2%}")
    
    # Return dictionary mapping stock names to weights
    portfolio_weights = {stock: weight for stock, weight in zip(stock_returns.columns, result.x)}
    return portfolio_weights


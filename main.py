from visualisation import plot_efficient_frontier, extract_regression_statistics, display_regression_models
from regression import setup_data, model_regression, retrieve_betas
from optimizer import optimize_portfolio, calculate_expected_return_vector
from helpers import calculate_sigma, get_risk_free_rate
import numpy as np
import pandas as pd


def calculate_portfolio_performance(weights, expected_returns, covariance_matrix, risk_free_rate):
    portfolio_return = np.dot(weights, expected_returns)
    portfolio_variance = np.dot(weights, np.dot(covariance_matrix, weights))
    portfolio_volatility = np.sqrt(portfolio_variance)
    
    if portfolio_volatility > 0:
        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility
    else:
        sharpe_ratio = 0.0
    
    return {
        'annualized_return': portfolio_return,
        'volatility': portfolio_volatility,
        'sharpe_ratio': sharpe_ratio
    }


def format_risk_free_rate(rate):
    if isinstance(rate, pd.Series):
        return float(rate.iloc[0])
    return float(rate)


def generate_portfolio_report(portfolio_weights, stock_returns, expected_returns, 
                              covariance_matrix, risk_free_rate):
    stock_list = list(stock_returns.columns)
    optimal_weights_array = np.array([portfolio_weights[stock] for stock in stock_list])
    
    # Calculate performance metrics for optimized portfolio
    optimized_performance = calculate_portfolio_performance(
        optimal_weights_array, expected_returns, covariance_matrix, risk_free_rate
    )
    
    # Calculate performance metrics for equal-weight benchmark
    num_stocks = len(stock_list)
    equal_weights = np.array([1.0 / num_stocks] * num_stocks)
    benchmark_performance = calculate_portfolio_performance(
        equal_weights, expected_returns, covariance_matrix, risk_free_rate
    )
    
    # Print report header
    print("\n" + "=" * 70)
    print("PORTFOLIO OPTIMIZATION REPORT")
    print("=" * 70)
    
    # Section 1: Portfolio Allocation (Trade List)
    print("\n1. OPTIMIZED PORTFOLIO ALLOCATION (Trade List)")
    print("-" * 70)
    print(f"{'Stock':<12} {'Allocation':>18} {'Status':>20}")
    print("-" * 70)
    
    excluded_stocks = []
    for stock, weight in portfolio_weights.items():
        is_excluded = weight < 0.001
        status = "EXCLUDED" if is_excluded else "INCLUDED"
        print(f"{stock:<12} {weight:>17.2%} {status:>20}")
        if is_excluded:
            excluded_stocks.append(stock)
    
    print("-" * 70)
    
    # Provide insight on excluded stocks
    if excluded_stocks:
        excluded_count = len(excluded_stocks)
        excluded_list = ", ".join(excluded_stocks)
        print(f"\n   Analysis: Optimizer excluded {excluded_count} stock(s): {excluded_list}")
        print("   Reason: These positions were eliminated due to either excessive")
        print("   individual risk or high correlation with other holdings, reducing")
        print("   their diversification benefit in the portfolio.")
    else:
        print("\n   Analysis: All stocks received non-zero allocations in the optimized portfolio.")
    
    # Section 2: Performance Comparison
    print("\n2. PERFORMANCE METRICS COMPARISON")
    print("-" * 70)
    print(f"{'Metric':<28} {'Optimized':>18} {'Equal Weight':>18}")
    print("-" * 70)
    
    opt_return = optimized_performance['annualized_return']
    opt_vol = optimized_performance['volatility']
    opt_sharpe = optimized_performance['sharpe_ratio']
    
    bench_return = benchmark_performance['annualized_return']
    bench_vol = benchmark_performance['volatility']
    bench_sharpe = benchmark_performance['sharpe_ratio']
    
    print(f"{'Annualized Return':<28} {opt_return:>17.2%} {bench_return:>17.2%}")
    print(f"{'Volatility (Risk)':<28} {opt_vol:>17.2%} {bench_vol:>17.2%}")
    print(f"{'Sharpe Ratio':<28} {opt_sharpe:>17.4f} {bench_sharpe:>17.4f}")
    print("-" * 70)
    
    # Section 3: Optimization Results
    print("\n3. OPTIMIZATION RESULTS")
    print("-" * 70)
    
    sharpe_difference = opt_sharpe - bench_sharpe
    return_difference = opt_return - bench_return
    volatility_reduction = bench_vol - opt_vol
    
    if sharpe_difference > 0:
        print("RESULT: Optimization Successful")
        print(f"  Sharpe Ratio Improvement: +{sharpe_difference:.4f}")
        print(f"  Return Enhancement: {return_difference:+.2%}")
        print(f"  Risk Reduction: {volatility_reduction:+.2%}")
        print("\n  Conclusion: The optimized portfolio demonstrates superior")
        print("  risk-adjusted returns compared to the equal-weight benchmark.")
    else:
        print("RESULT: Optimization Analysis Complete")
        print(f"  Sharpe Ratio Change: {sharpe_difference:.4f}")
        print(f"  Return Change: {return_difference:+.2%}")
        print(f"  Risk Change: {volatility_reduction:+.2%}")
        print("\n  Note: The equal-weight strategy shows comparable or superior")
        print("  risk-adjusted performance. This may indicate limited diversification")
        print("  benefits available from optimization given the current asset set.")
    
    print("\n" + "=" * 70 + "\n")


def main():
    # Main execution function for portfolio optimization and reporting.
    # This function orchestrates the complete workflow:
    # 1. Data preparation and analysis
    # 2. Portfolio optimization
    # 3. Performance reporting
    # 4. Visualization
    # Define stock universe
    tickers = ['NVDA', 'LULU', 'JPM', 'SLV']
    
    # Load and prepare market data
    stock_returns, market_returns = setup_data(tickers)
    
    # Calculate required inputs for optimization and analysis
    # These calculations are done once and reused throughout
    regression_models = model_regression(stock_returns, market_returns)
    stock_betas = retrieve_betas(regression_models)
    expected_returns = calculate_expected_return_vector(stock_returns, stock_betas, market_returns)
    covariance_matrix = calculate_sigma(stock_returns)
    risk_free_rate = format_risk_free_rate(get_risk_free_rate())
    
    # Display regression models for each stock
    regression_statistics = extract_regression_statistics(regression_models, stock_returns, market_returns)
    display_regression_models(regression_models, stock_returns, market_returns, regression_statistics)
    
    # Optimize portfolio allocation using pre-calculated values to avoid duplication
    optimized_portfolio = optimize_portfolio(
        stock_returns, market_returns,
        expected_returns=expected_returns,
        sigma=covariance_matrix,
        risk_free_rate=risk_free_rate
    )
    
    # Generate and display performance report
    generate_portfolio_report(
        optimized_portfolio, stock_returns, expected_returns, 
        covariance_matrix, risk_free_rate
    )
    
    # Generate visualization
    plot_efficient_frontier(
        optimized_portfolio, stock_returns, expected_returns, covariance_matrix, risk_free_rate
    )


if __name__ == '__main__':
    main()
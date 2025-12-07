import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from scipy.optimize import minimize


def extract_regression_statistics(models, stock_returns, market_returns):
    regression_stats = {}
    
    # Prepare market returns for R-squared calculation
    if isinstance(market_returns, pd.Series) or market_returns.shape[1] == 1:
        X = market_returns.values.reshape(-1, 1)
    else:
        X = market_returns.values
    
    for stock in stock_returns.columns:
        model = models[stock]
        y = stock_returns[stock].values
        
        # Extract model parameters directly from fitted model
        beta = model.coef_[0]
        alpha = model.intercept_
        
        # Use model's score method to get R-squared (more efficient)
        r_squared = model.score(X, y)
        
        # Calculate annualized alpha (multiply by 252 trading days)
        alpha_annualized = alpha * 252
        
        regression_stats[stock] = {
            'beta': beta,
            'alpha': alpha,
            'alpha_annualized': alpha_annualized,
            'r_squared': r_squared
        }
    
    return regression_stats


def display_regression_models(models, stock_returns, market_returns, regression_stats):
    num_stocks = len(stock_returns.columns)
    
    # Calculate grid dimensions for subplots
    cols = 2
    rows = (num_stocks + 1) // 2
    
    # Prepare market returns for plotting
    if isinstance(market_returns, pd.Series) or market_returns.shape[1] == 1:
        market_returns_array = market_returns.values.flatten()
    else:
        market_returns_array = market_returns.iloc[:, 0].values
    
    # Create figure with subplots
    fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows))
    axes = axes.flatten() if num_stocks > 1 else [axes]
    
    for idx, stock in enumerate(stock_returns.columns):
        ax = axes[idx]
        model = models[stock]
        stock_returns_array = stock_returns[stock].values
        
        # Get regression statistics
        stats = regression_stats[stock]
        beta = stats['beta']
        alpha = stats['alpha']
        r_squared = stats['r_squared']
        
        # Plot scatter of actual data points
        ax.scatter(market_returns_array, stock_returns_array, alpha=0.5, s=20, 
                  color='blue', label='Data Points')
        
        # Plot regression line
        x_line = np.linspace(market_returns_array.min(), market_returns_array.max(), 100)
        y_line = alpha + beta * x_line
        ax.plot(x_line, y_line, 'r-', linewidth=2, label='Regression Line')
        
        # Formatting
        ax.set_xlabel('Market Return', fontsize=10)
        ax.set_ylabel('Stock Return', fontsize=10)
        ax.set_title(f'{stock} (β={beta:.3f}, R²={r_squared:.3f})', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
        
        # Add equation text
        equation_text = f'y = {alpha:.6f} + {beta:.4f}x'
        ax.text(0.05, 0.95, equation_text, transform=ax.transAxes, 
               fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', 
               facecolor='wheat', alpha=0.5))
    
    # Hide unused subplots
    for idx in range(num_stocks, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('CAPM Regression Models: Stock Returns vs Market Returns', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()
    
    # Also print summary table
    print("\n" + "=" * 70)
    print("STOCK REGRESSION MODELS SUMMARY (CAPM Analysis)")
    print("=" * 70)
    print("\nModel: Stock Return = Alpha + Beta * Market Return")
    print("-" * 70)
    print(f"{'Stock':<10} {'Beta':>12} {'Alpha (Daily)':>18} {'Alpha (Annual)':>18} {'R-Squared':>12}")
    print("-" * 70)
    
    for stock in stock_returns.columns:
        stats = regression_stats[stock]
        beta = stats['beta']
        alpha_daily = stats['alpha']
        alpha_annual = stats['alpha_annualized']
        r_squared = stats['r_squared']
        
        print(f"{stock:<10} {beta:>11.4f} {alpha_daily:>17.6f} {alpha_annual:>17.4f} {r_squared:>11.4f}")
    
    print("-" * 70)
    print("\nInterpretation:")
    print("  Beta: Measures stock's sensitivity to market movements.")
    print("        Beta > 1: More volatile than market, Beta < 1: Less volatile")
    print("  Alpha: Stock's excess return not explained by market (annualized shown)")
    print("  R-Squared: Proportion of stock's variance explained by market (0-1 scale)")
    print("\n" + "=" * 70 + "\n")

def calculate_efficient_frontier(expected_returns: np.array, sigma: np.array, num_points: int = 50):
    n = len(expected_returns)
    frontier_returns = []
    frontier_volatilities = []
    
    # Find min and max possible returns
    min_return = np.min(expected_returns)
    max_return = np.max(expected_returns)
    target_returns = np.linspace(min_return, max_return, num_points)
    
    # Optimize for each target return
    for target_return in target_returns:
        # Objective: minimize portfolio variance
        def portfolio_variance(weights):
            return np.dot(weights, np.dot(sigma, weights))
        
        # Constraints: weights sum to 1, expected return equals target
        constraints = (
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: np.dot(w, expected_returns) - target_return}
        )
        bounds = tuple((0, 1) for _ in range(n))
        initial_weights = np.array([1.0 / n] * n)
        
        result = minimize(portfolio_variance, initial_weights, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        if result.success:
            portfolio_return = np.dot(result.x, expected_returns)
            portfolio_vol = np.sqrt(np.dot(result.x, np.dot(sigma, result.x)))
            frontier_returns.append(portfolio_return)
            frontier_volatilities.append(portfolio_vol)
    
    return np.array(frontier_returns), np.array(frontier_volatilities)

def distance_to_frontier(return_val: float, vol_val: float, frontier_returns: np.array, frontier_vols: np.array) -> float:
    # Find the closest point on the frontier
    distances = np.sqrt((frontier_returns - return_val)**2 + (frontier_vols - vol_val)**2)
    return np.min(distances)

def monte_carlo_simulation(expected_returns: np.array, sigma: np.array, num_simulations: int = 5000):
    n = len(expected_returns)
    sim_returns = []
    sim_volatilities = []
    sim_sharpe_ratios = []
    
    # Running the Monte Carlo simulations
    for i in range(num_simulations):
        # Generate random weights for the portfolio
        w = np.random.rand(n)
        w = w / np.sum(w)  # Normalize to sum to 1

        # Calculate statistics for the portfolio
        ret = np.dot(w, expected_returns)
        vol = np.sqrt(np.dot(w, np.dot(sigma, w)))
        sharpe = ret / vol

        # Store the results
        sim_returns.append(ret)
        sim_volatilities.append(vol)
        sim_sharpe_ratios.append(sharpe)
    
    return np.array(sim_returns), np.array(sim_volatilities), np.array(sim_sharpe_ratios)

def calculate_capital_market_line(risk_free_rate, optimal_return, optimal_vol, max_vol):
    # Calculate the slope of the CML (Sharpe ratio of the optimal portfolio)
    if optimal_vol > 0:
        sharpe_ratio = (optimal_return - risk_free_rate) / optimal_vol
    else:
        sharpe_ratio = 0
    
    # Generate volatility points for the CML (from 0 to max_vol)
    cml_vols = np.linspace(0, max_vol, 100)
    
    # Calculate corresponding returns using CML formula
    cml_returns = risk_free_rate + sharpe_ratio * cml_vols
    
    return cml_vols, cml_returns, sharpe_ratio


def plot_efficient_frontier(portfolio: dict, stock_returns: pd.DataFrame, expected_returns: np.array, sigma: np.array,
                            risk_free_rate: float, num_simulations: int = 5000, num_frontier_points: int = 50):
    # Calculate efficient frontier
    print("Calculating efficient frontier...")
    frontier_returns, frontier_vols = calculate_efficient_frontier(expected_returns, sigma, num_frontier_points)
    
    # Run Monte Carlo simulation
    print(f"Running Monte Carlo simulation with {num_simulations} portfolios...")
    sim_returns, sim_volatilities, sim_sharpe_ratios = monte_carlo_simulation(
        expected_returns, sigma, num_simulations
    )
    
    # Calculate distances to frontier for each simulated portfolio
    print("Calculating distances to efficient frontier...")
    distances = []
    for ret, vol in zip(sim_returns, sim_volatilities):
        dist = distance_to_frontier(ret, vol, frontier_returns, frontier_vols)
        distances.append(dist)
    distances = np.array(distances)
    
    # Normalize distances to 0-1 range for color coding
    max_dist = np.max(distances)
    if max_dist > 0:
        normalized_distances = distances / max_dist
    else:
        normalized_distances = distances
    
    # Categorize into 3 ranges: green (closest), yellow (medium), red (sub-optimal)
    colors = []
    for dist in normalized_distances:
        if dist < 0.33:  # Closest to frontier
            colors.append('green')
        elif dist < 0.67:  # Medium
            colors.append('yellow')
        else:  # Sub-optimal
            colors.append('red')
    
    # Calculate optimal portfolio statistics
    stock_list = list(stock_returns.columns)
    optimal_weights = np.array([portfolio[stock] for stock in stock_list])
    optimal_return = np.dot(optimal_weights, expected_returns)
    optimal_vol = np.sqrt(np.dot(optimal_weights, np.dot(sigma, optimal_weights)))
    
    # Calculate Capital Market Line
    max_vol = max(np.max(frontier_vols), np.max(sim_volatilities), optimal_vol)
    cml_vols, cml_returns, cml_slope = calculate_capital_market_line(
        risk_free_rate, optimal_return, optimal_vol, max_vol
    )
    
    # Plot
    plt.figure(figsize=(12, 8))
    
    # Plot Monte Carlo simulated portfolios with color coding (vectorized for efficiency)
    green_mask = np.array(colors) == 'green'
    yellow_mask = np.array(colors) == 'yellow'
    red_mask = np.array(colors) == 'red'
    
    if np.any(green_mask):
        plt.scatter(sim_volatilities[green_mask], sim_returns[green_mask], 
                   c='green', alpha=0.3, s=10, zorder=1)
    if np.any(yellow_mask):
        plt.scatter(sim_volatilities[yellow_mask], sim_returns[yellow_mask], 
                   c='yellow', alpha=0.3, s=10, zorder=1)
    if np.any(red_mask):
        plt.scatter(sim_volatilities[red_mask], sim_returns[red_mask], 
                   c='red', alpha=0.3, s=10, zorder=1)
    
    # Plot efficient frontier
    plt.plot(frontier_vols, frontier_returns, 'b-', linewidth=2, label='Efficient Frontier', zorder=3)
    
    # Plot Capital Market Line (CML)
    plt.plot(cml_vols, cml_returns, 'g--', linewidth=2, label='Capital Market Line (CML)', zorder=4)
    
    # Plot risk-free rate point
    plt.scatter(0, risk_free_rate, c='orange', marker='o', s=200, 
                label='Risk-Free Rate', zorder=5, edgecolors='black', linewidths=1.5)
    
    # Plot optimal portfolio (tangent point)
    plt.scatter(optimal_vol, optimal_return, c='blue', marker='*', s=500, 
                label='Optimal Portfolio (Tangent)', zorder=6, edgecolors='black', linewidths=1.5)
    
    plt.xlabel('Volatility (Standard Deviation)', fontsize=12)
    plt.ylabel('Expected Return', fontsize=12)
    plt.title('Efficient Frontier with Capital Market Line and Monte Carlo Portfolio Cloud', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Create combined legend
    legend_elements = [
        Line2D([0], [0], color='blue', linewidth=2, label='Efficient Frontier'),
        Line2D([0], [0], color='green', linestyle='--', linewidth=2, label='Capital Market Line (CML)'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', 
               markersize=15, label='Optimal Portfolio (Tangent)', markeredgecolor='black', markeredgewidth=1.5, linestyle='None'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', 
               markersize=10, label='Risk-Free Rate', markeredgecolor='black', markeredgewidth=1.5, linestyle='None'),
        Patch(facecolor='green', alpha=0.5, label='Close to Efficient Frontier'),
        Patch(facecolor='yellow', alpha=0.5, label='Medium Distance'),
        Patch(facecolor='red', alpha=0.5, label='Sub-optimal')
    ]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    plt.show()
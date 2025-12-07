import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from scipy.optimize import minimize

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

def plot_efficient_frontier(portfolio: dict, stock_returns: pd.DataFrame, expected_returns: np.array, sigma: np.array,
                            num_simulations: int = 5000, num_frontier_points: int = 50):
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
    
    # Plot
    plt.figure(figsize=(12, 8))
    
    # Plot efficient frontier
    plt.plot(frontier_vols, frontier_returns, 'b-', linewidth=2, label='Efficient Frontier', zorder=3)
    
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
    
    # Plot optimal portfolio
    plt.scatter(optimal_vol, optimal_return, c='blue', marker='*', s=500, 
                label='Optimal Portfolio', zorder=4, edgecolors='black', linewidths=1.5)
    
    plt.xlabel('Volatility (Standard Deviation)', fontsize=12)
    plt.ylabel('Expected Return', fontsize=12)
    plt.title('Efficient Frontier with Monte Carlo Portfolio Cloud', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Create combined legend
    legend_elements = [
        Line2D([0], [0], color='blue', linewidth=2, label='Efficient Frontier'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='blue', 
               markersize=15, label='Optimal Portfolio', markeredgecolor='black', markeredgewidth=1.5, linestyle='None'),
        Patch(facecolor='green', alpha=0.5, label='Close to Efficient Frontier'),
        Patch(facecolor='yellow', alpha=0.5, label='Medium Distance'),
        Patch(facecolor='red', alpha=0.5, label='Sub-optimal')
    ]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    plt.show()
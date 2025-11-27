import pandas as pd
import numpy as np
from scipy.optimize import minimize
import os

# Configuration
DATA_FILE = 'data/market_history.csv'
RISK_FREE_RATE = 0.04  # Approx current yield of safe cash (4%)

def load_data():
    """Loads the stock history we downloaded in Step 1"""
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Could not find {DATA_FILE}. Run market_data_engine.py first!")
    
    # Read CSV, set Date as index
    df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
    return df

def get_portfolio_metrics(weights, mean_returns, cov_matrix):
    """
    Given a set of weights (e.g., 50% stocks, 50% bonds), 
    calculate the Portfolio Return and Portfolio Volatility (Risk).
    """
    # Portfolio Return = Sum of (Weight * Asset Return)
    returns = np.sum(mean_returns * weights) * 252
    
    # Portfolio Risk = Sqrt(Transpose(Weights) * Covariance * Weights)
    # This accounts for how assets move together (correlation)
    std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
    
    return returns, std

def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    """
    Helper function for the optimizer.
    Sharpe Ratio = (Return - RiskFree) / Risk
    We want to MAXIMIZE Sharpe, but Scipy only knows how to MINIMIZE things.
    So we minimize the NEGATIVE Sharpe.
    """
    p_ret, p_var = get_portfolio_metrics(weights, mean_returns, cov_matrix)
    return -(p_ret - risk_free_rate) / p_var

def optimize_portfolio(mean_returns, cov_matrix):
    """
    The Core AI: Uses Scipy to find the mathematical 'sweet spot'
    """
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix, RISK_FREE_RATE)
    
    # Constraints: 
    # 1. Sum of weights must be 1.0 (100% of money invested)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    # Bounds: 
    # Each asset can be between 0% and 100% (No short selling)
    bounds = tuple((0.0, 1.0) for asset in range(num_assets))
    
    # Initial Guess: Equal weight to everyone
    init_guess = num_assets * [1. / num_assets,]
    
    print("--- AI Optimization in Progress... ---")
    
    result = minimize(neg_sharpe_ratio, init_guess, args=args,
                      method='SLSQP', bounds=bounds, constraints=constraints)
    
    return result.x

def main():
    print("--- WealthGenius: Optimization Engine ---")
    
    # 1. Load Data
    prices = load_data()
    assets = prices.columns.tolist()
    
    # 2. Calculate Annual Metrics
    returns = prices.pct_change().dropna()
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    
    # 3. Optimize
    optimal_weights = optimize_portfolio(mean_returns, cov_matrix)
    
    # 4. Display Results
    print("\n" + "="*40)
    print("OPTIMAL AI PORTFOLIO (Max Sharpe Ratio)")
    print("="*40)
    
    allocation = dict(zip(assets, optimal_weights))
    
    for asset, weight in allocation.items():
        percentage = weight * 100
        # Only show assets with > 1% allocation
        if percentage > 1.0:
            print(f"{asset.ljust(15)}: {percentage:.2f}%")
            
    # Calculate stats for this optimized portfolio
    opt_ret, opt_risk = get_portfolio_metrics(optimal_weights, mean_returns, cov_matrix)
    
    print("-" * 40)
    print(f"Expected Annual Return : {opt_ret*100:.2f}%")
    print(f"Expected Annual Risk   : {opt_risk*100:.2f}%")
    print(f"Sharpe Ratio           : {(opt_ret - RISK_FREE_RATE) / opt_risk:.2f}")
    print("=" * 40)

if __name__ == "__main__":
    main()

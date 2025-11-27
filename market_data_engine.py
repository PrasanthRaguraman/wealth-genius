import yfinance as yf
import pandas as pd
import numpy as np
import os

# 1. Configuration
# We use ETFs to represent entire asset classes
ASSETS = {
    'US_Stocks': 'SPY',
    'Tech_Stocks': 'QQQ',
    'Bonds': 'AGG',
    'Real_Estate': 'VNQ',
    'Gold': 'GLD'
}

START_DATE = "2015-01-01"
DATA_FOLDER = "data"

def ensure_data_folder():
    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)

def fetch_market_data(tickers):
    """
    Downloads historical data for the given tickers.
    """
    print(f"--- Downloading Data for: {', '.join(tickers)} ---")

    # FIX: Explicitly set auto_adjust=True to handle splits/dividends
    # This returns 'Close' which is already adjusted. 'Adj Close' is no longer used.
    data = yf.download(tickers, start=START_DATE, auto_adjust=True)['Close']

    # Check if data is empty (common error if no internet)
    if data.empty:
        raise ConnectionError("No data downloaded. Check your internet connection or ticker symbols.")

    return data

def calculate_metrics(prices_df):
    """
    Calculates the 'Risk' and 'Return' for each asset class.
    This is the 'Input' for our AI optimization engine.
    """
    # 1. Calculate Daily Returns (Percentage change from previous day)
    daily_returns = prices_df.pct_change().dropna()

    # 2. Calculate Annualized Expected Return (Mean of daily returns * 252 trading days)
    # We use a simple historical mean here. (Phase 2 will use AI prediction)
    expected_returns = daily_returns.mean() * 252

    # 3. Calculate Annualized Volatility (Standard Deviation * sqrt(252))
    # This represents 'Risk'. Higher number = bumpier ride.
    volatility = daily_returns.std() * np.sqrt(252)

    # 4. Correlation Matrix (How assets move together)
    # Crucial for diversification logic.
    correlation = daily_returns.corr()

    return expected_returns, volatility, correlation

def main():
    ensure_data_folder()

    # Convert dictionary to list of tickers
    ticker_list = list(ASSETS.values())

    try:
        # Step A: Get Data
        prices = fetch_market_data(ticker_list)

        # Save raw data to CSV for inspection
        csv_path = os.path.join(DATA_FOLDER, 'market_history.csv')
        prices.to_csv(csv_path)
        print(f"Success! Raw data saved to {csv_path}")

        # Step B: Analyze Data
        means, vols, corr = calculate_metrics(prices)

        print("\n--- AI Market Analysis (Annualized) ---")
        results = pd.DataFrame({
            'Expected Return': means,
            'Risk (Volatility)': vols
        })

        # Sort by best return
        print(results.sort_values(by='Expected Return', ascending=False))

        print("\n--- Correlation Matrix (Diversification Check) ---")
        print(corr.round(2))

        print("\n[System Ready] Data layer is complete. Ready for Optimization Engine.")

    except Exception as e:
        print(f"Error: {e}")
        print("Tip: If you don't have internet, yfinance won't work.")

if __name__ == "__main__":
    main()



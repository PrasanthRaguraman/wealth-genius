import pandas as pd
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
import os

# --- CONFIGURATION ---
DATA_FILE = 'data/market_history.csv'

class RoboAdvisor:
    def __init__(self):
        print("Initializing WealthGenius AI...")
        self.data = self._load_data()
        self.assets = self.data.columns.tolist()
        
    def _load_data(self):
        if not os.path.exists(DATA_FILE):
            raise FileNotFoundError("Market data not found. Run market_data_engine.py first.")
        return pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)

    def get_market_prediction(self):
        """
        Runs the Machine Learning model (Phase 3 logic) to predict trend.
        Returns: 'BULL' (Up) or 'BEAR' (Down) and Confidence score.
        """
        # Feature Engineering (Simplified)
        df = self.data[['SPY']].copy()
        df['Return'] = df['SPY'].pct_change()
        df['Momentum'] = np.where(df['SPY'] > df['SPY'].rolling(50).mean(), 1, 0)
        df['Target'] = np.where(df['SPY'].shift(-1) > df['SPY'], 1, 0)
        df = df.dropna()
        
        # Train
        X = df[['Return', 'Momentum']]
        y = df['Target']
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        # Predict Tomorrow
        latest = X.iloc[[-1]]
        prediction = model.predict(latest)[0]
        confidence = model.predict_proba(latest)[0][prediction]
        
        return ("BULL" if prediction == 1 else "BEAR"), confidence

    def get_optimal_weights(self):
        """
        Runs the Optimization (Phase 2 logic) to get Max Sharpe Portfolio.
        """
        returns = self.data.pct_change().dropna()
        mean_ret = returns.mean() * 252
        cov_matrix = returns.cov() * 252
        
        def neg_sharpe(weights):
            p_ret = np.sum(mean_ret * weights)
            p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return -(p_ret - 0.04) / p_vol # Assuming 4% risk free

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.0, 1.0) for _ in range(len(self.assets)))
        init_guess = [1./len(self.assets)] * len(self.assets)
        
        result = minimize(neg_sharpe, init_guess, bounds=bounds, constraints=constraints)
        return dict(zip(self.assets, result.x))

    def generate_advice(self, age, amount, risk_tolerance):
        """
        The Master Logic: Combines User Info + Math + AI Prediction
        """
        print(f"\nAnalyzing Profile for Age {age}, Risk {risk_tolerance}/10...")
        
        # 1. Get Base AI Optimization
        raw_weights = self.get_optimal_weights()
        
        # 2. Get AI Market Forecast
        trend, confidence = self.get_market_prediction()
        print(f"AI Market Forecast: {trend} (Confidence: {confidence*100:.1f}%)")
        
        # 3. Calculate Risk Adjustment (Tactical Asset Allocation)
        # Convert user risk (1-10) to an equity exposure percentage
        # Example: Risk 10 = 100% exposure to the Optimized Portfolio
        #          Risk 1 = 10% exposure (Rest in Cash)
        
        exposure_multiplier = risk_tolerance / 10.0
        
        # TACTICAL ADJUSTMENT:
        # If AI says Bear Market with high confidence, force reduce exposure
        if trend == "BEAR" and confidence > 0.60:
            print(">>> AI ALERT: Market downturn predicted. Reducing risk exposure automatically.")
            exposure_multiplier *= 0.80 # Reduce by 20%
        
        # If AI says Bull Market, slightly boost (capped at 1.0)
        elif trend == "BULL" and confidence > 0.60:
            print(">>> AI ALERT: Strong uptrend detected. Maximizing efficiency.")
            exposure_multiplier = min(1.0, exposure_multiplier * 1.1)

        # 4. Final Portfolio Construction
        final_portfolio = {}
        cash_weight = 1.0 - exposure_multiplier
        
        for asset, weight in raw_weights.items():
            final_portfolio[asset] = weight * exposure_multiplier
            
        # Add the "Safe Haven" (Cash/Bonds buffer)
        final_portfolio['CASH_RESERVE'] = cash_weight
        
        return final_portfolio

# --- RUN INTERFACE ---
if __name__ == "__main__":
    advisor = RoboAdvisor()
    
    print("\n" + "="*40)
    print("  WEALTH GENIUS AI - CLIENT ONBOARDING")
    print("="*40)
    
    try:
        u_age = int(input("Enter your Age: "))
        u_amt = float(input("Enter Investment Amount ($): "))
        u_risk = int(input("Enter Risk Tolerance (1-10): "))
        
        portfolio = advisor.generate_advice(u_age, u_amt, u_risk)
        
        print("\n" + "="*40)
        print("  FINAL AI RECOMMENDATION")
        print("="*40)
        
        for asset, weight in portfolio.items():
            if weight > 0.01: # Show if > 1%
                val = weight * u_amt
                print(f"{asset.ljust(15)}: {weight*100:5.1f}%  |  ${val:,.2f}")
                
        print("="*40)
        
    except ValueError:
        print("Invalid input. Please enter numbers only.")

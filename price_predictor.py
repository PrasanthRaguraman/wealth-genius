import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# Configuration
DATA_FILE = 'data/market_history.csv'
TARGET_ASSET = 'SPY' # Predicting the S&P 500

def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Run market_data_engine.py first!")
    return pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)

def prepare_features(df, asset):
    """
    Feature Engineering: Creating data inputs for the AI.
    The AI needs 'clues' to predict the future.
    """
    # 1. Isolate the asset we want to predict
    data = df[[asset]].copy()
    data = data.rename(columns={asset: 'Close'})
    
    # 2. Create 'Lagged' features (What happened yesterday?)
    # Return_1d: Did it go up yesterday?
    data['Return_1d'] = data['Close'].pct_change()
    
    # Return_5d: What is the trend over the last week?
    data['Return_5d'] = data['Close'].pct_change(5)
    
    # Volatility_5d: How nervous is the market?
    data['Vol_5d'] = data['Return_1d'].rolling(window=5).std()
    
    # Momentum: Is the price above the 50-day average?
    data['MA_50'] = data['Close'].rolling(window=50).mean()
    data['Momentum'] = np.where(data['Close'] > data['MA_50'], 1, 0)
    
    # 3. Create the 'Target' (What we want to predict)
    # If tomorrow's price is higher than today's, Target = 1 (Buy). Else 0 (Sell).
    # We shift -1 to compare "Today" vs "Tomorrow"
    data['Target'] = np.where(data['Close'].shift(-1) > data['Close'], 1, 0)
    
    # Drop empty rows (NaN) created by rolling windows
    data = data.dropna()
    
    return data

def train_model(data):
    """
    Trains the Brain.
    """
    # Define inputs (X) and output (y)
    features = ['Return_1d', 'Return_5d', 'Vol_5d', 'Momentum']
    X = data[features]
    y = data['Target']
    
    # Split data: Train on the past (80%), Test on the recent past (20%)
    # shuffle=False is CRITICAL for time-series (can't cheat by seeing the future)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Initialize the Random Forest (A collection of decision trees)
    model = RandomForestClassifier(n_estimators=100, min_samples_split=10, random_state=42)
    
    # Train
    print("--- Training AI Model on historical patterns... ---")
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    return model, accuracy

def main():
    print(f"--- WealthGenius: AI Predictor ({TARGET_ASSET}) ---")
    
    # 1. Load
    raw_data = load_data()
    
    # 2. Prepare
    print("Feature Engineering...")
    ai_data = prepare_features(raw_data, TARGET_ASSET)
    
    # 3. Train
    model, acc = train_model(ai_data)
    
    print(f"\nModel Accuracy on Test Data: {acc*100:.2f}%")
    print("(Note: >50% is good in finance. >55% is Hedge Fund level.)")
    
    # 4. Predict Tomorrow
    # We take the very last row of data (today) to predict tomorrow
    latest_data = ai_data.iloc[[-1]][['Return_1d', 'Return_5d', 'Vol_5d', 'Momentum']]
    prediction = model.predict(latest_data)
    probability = model.predict_proba(latest_data)
    
    print("\n" + "="*40)
    print(f"AI PREDICTION FOR TOMORROW ({TARGET_ASSET})")
    print("="*40)
    
    direction = "UP (BULLISH)" if prediction[0] == 1 else "DOWN (BEARISH)"
    confidence = probability[0][prediction[0]] * 100
    
    print(f"Direction  : {direction}")
    print(f"Confidence : {confidence:.2f}%")
    print("="*40)
    
    if prediction[0] == 1 and confidence > 60:
        print(">>> ACTION: OVERWEIGHT EQUITIES")
    elif prediction[0] == 0 and confidence > 60:
        print(">>> ACTION: MOVE TO CASH / BONDS")
    else:
        print(">>> ACTION: HOLD NEUTRAL")

if __name__ == "__main__":
    main()

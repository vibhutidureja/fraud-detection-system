# train.py
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import joblib

def train_production_model():
    print("⏳ Initializing baseline generation...")
    np.random.seed(42)
    
    # 1. Generate normal synthetic transactions (Class 0)
    normal_data = np.random.randn(2000, 3)
    
    # 2. Generate anomalous fraud transactions (Class 1)
    fraud_data = np.random.randn(100, 3) + np.array([2.5, 3.0, -2.0])
    
    # Assemble dataframe matrix
    X = np.vstack([normal_data, fraud_data])
    y = np.array([0] * 2000 + [1] * 100)
    
    df = pd.DataFrame(X, columns=['v1_distance', 'v2_velocity', 'v3_frequency'])
    
    print(class_counts := f"📊 Dataset profiles compiled. Clean: {2000} | Anomalies: {100}")
    
    # Train robust classifier weights
    model = XGBClassifier(n_estimators=50, max_depth=4, random_state=42)
    model.fit(df, y)
    
    # Persist production binary asset to workspace path
    MODEL_PATH = "fraud_xgb_model.pkl"
    joblib.dump(model, MODEL_PATH)
    print(f"📦 Production asset successfully serialized: -> `{MODEL_PATH}`")

if __name__ == "__main__":
    train_production_model()
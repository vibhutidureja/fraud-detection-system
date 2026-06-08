import requests  # 👈 Pure module import takki Pylance khush rahe
import random
import time

PREDICT_URL = "http://127.0.0.1:8000/predict"
FEEDBACK_URL = "http://127.0.0.1:8000/feedback"

print("📡 Ingesting transactions with real-time feedback loop automation...\n")

for i in range(30):
    txn_id = f"TXN_METRIC_{2000 + i}"
    
    # 🎯 Properly structured features payload matching our schema
    payload = {
        "transaction_id": txn_id,
        "user_id": f"USER_{random.randint(100, 999)}",
        "amount": round(random.uniform(15.0, 600.0), 2),
        "v1_distance": round(random.uniform(-1.5, 1.5), 4),
        "v2_velocity": round(random.uniform(-1.2, 1.2), 4),
        "v3_frequency": round(random.uniform(0.1, 2.5), 4)
    }
    
    try:
        # 🟢 Clean direct call (No Pylance import warnings)
        res = requests.post(PREDICT_URL, json=payload)
        
        if res.status_code == 200:
            is_fraud_predicted = res.json().get("is_fraud")
            print(f"✅ Prediction Complete for {txn_id} -> Pred_Fraud: {is_fraud_predicted}")
            
            # Simulated delay for bank verification callback loop
            time.sleep(0.05)
            
            # Introducing 15% random variance to test our newly made accuracy matrix charts
            actual_label = int(is_fraud_predicted) if random.random() > 0.15 else random.choice([0, 1])
            
            feedback_payload = {
                "transaction_id": txn_id,
                "actual_label": actual_label
            }
            
            feedback_res = requests.post(FEEDBACK_URL, json=feedback_payload)
            if feedback_res.status_code == 200:
                print(f"   📥 Feedback Captured: Actual={actual_label}")
                
    except Exception as e:
        print(f"💥 Simulation interrupted: {e}")
        break
        
    time.sleep(0.1)

print("\n🚀 Production Analytics & Accuracy Matrix stream completed!")
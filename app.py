from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from schema import TransactionInput, PredictionResponse, FeedbackInput 
import pandas as pd
import numpy as np
import joblib
import os
import json
import redis

MODEL_PATH = "fraud_xgb_model.pkl"
DATA_PATH = "creditcard.csv"

redis_client = None
live_buffer = [] 
BUFFER_LIMIT = 2000
REDIS_KEY = "fraud_live_buffer"  # 👈 🟢 FIXED: Missing variable defined globally

# Stores pairs of: {"predicted": bool, "actual": int} mapped by transaction_id
evaluation_store = {} 

@asynccontextmanager
async def lifespan(app: FastAPI):
    global redis_client
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"🚨 Model binary missing: {MODEL_PATH}")
    app.state.model = joblib.load(MODEL_PATH)
    
    try:
        redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
        redis_client.ping()
        print("🗄️ Redis Data Layer status: CONNECTED")
    except Exception:
        redis_client = None
        print("⚠️ Redis Offline! Engaging Local Thread-Safe Fallback Buffer.")
    
    if os.path.exists(DATA_PATH):
        raw_df = pd.read_csv(DATA_PATH, nrows=2000)
        ref_df = pd.DataFrame()
        ref_df['v1_distance'] = raw_df['V1']
        ref_df['v2_velocity'] = raw_df['V2']
        ref_df['v3_frequency'] = raw_df['V3']
        app.state.reference_data = ref_df
    else:
        np.random.seed(42)
        app.state.reference_data = pd.DataFrame(np.random.randn(1000, 3), columns=['v1_distance', 'v2_velocity', 'v3_frequency'])
    yield

app = FastAPI(title="⚡ Enterprise Fraud Engine & Monitoring Hub", version="4.0.0", lifespan=lifespan)

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def detect_fraud(payload: TransactionInput):
    try:
        features = {'v1_distance': payload.v1_distance, 'v2_velocity': payload.v2_velocity, 'v3_frequency': payload.v3_frequency}
        input_df = pd.DataFrame([features])
        prob = float(app.state.model.predict_proba(input_df)[0][1])
        is_fraud = prob > 0.15
        
        # Buffer logging for drift
        if redis_client:
            redis_client.rpush(REDIS_KEY, json.dumps(features))
            redis_client.ltrim(REDIS_KEY, -BUFFER_LIMIT, -1)
        else:
            live_buffer.append(features)
            if len(live_buffer) > BUFFER_LIMIT: live_buffer.pop(0)
            
        # Save prediction state temporarily for accuracy checking later
        evaluation_store[payload.transaction_id] = {"predicted": is_fraud, "actual": None}
        
        return PredictionResponse(
            transaction_id=payload.transaction_id,
            fraud_probability=round(prob, 4),
            is_fraud=is_fraud,
            status="FLAGGED_FOR_REVIEW" if is_fraud else "APPROVED"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Feedback receiver from Bank
@app.post("/feedback", status_code=status.HTTP_200_OK)
async def submit_feedback(feedback: FeedbackInput):
    if feedback.transaction_id in evaluation_store:
        evaluation_store[feedback.transaction_id]["actual"] = feedback.actual_label
        return {"status": "SUCCESS", "message": f"Ground truth captured for {feedback.transaction_id}"}
    raise HTTPException(status_code=404, detail="Transaction ID not found in active window memory.")

# Live Accuracy Telemetry Dashboard
@app.get("/monitoring/accuracy", response_class=HTMLResponse)
def generate_accuracy_report():
    evaluated_pairs = [v for v in evaluation_store.values() if v["actual"] is not None]
    
    if len(evaluated_pairs) < 5:
        return """
        <div style='font-family: Arial, sans-serif; padding: 40px; text-align: center;'>
            <h3 style='color: #f0ad4e;'>📈 Insufficient Evaluated Labels</h3>
            <p>Need at least 5 resolved bank feedback callbacks to calculate metrics.</p>
        </div>
        """
        
    tp = fp = tn = fn = 0
    for item in evaluated_pairs:
        pred = item["predicted"]  
        act = item["actual"]      
        
        if pred == True and act == 1: tp += 1
        elif pred == True and act == 0: fp += 1
        elif pred == False and act == 0: tn += 1
        elif pred == False and act == 1: fn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return f"""
    <html>
        <head>
            <title>Accuracy Telemetry</title>
            <style>
                body {{ font-family: 'Segoe UI', sans-serif; margin: 40px; background-color: #f4f6f9; }}
                .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-top: 20px; }}
                .card {{ background: white; padding: 25px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); text-align: center; border-top: 4px solid #2563eb; }}
                .card.f1 {{ border-top-color: #10b981; }}
                .card h3 {{ margin: 0; color: #6b7280; font-size: 0.9rem; text-transform: uppercase; }}
                .card p {{ margin: 10px 0 0 0; font-size: 2rem; font-weight: bold; color: #1f2937; }}
                .matrix-table {{ width: 100%; margin-top: 30px; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; }}
                .matrix-table th, .matrix-table td {{ padding: 15px; text-align: center; border: 1px solid #e5e7eb; }}
                .matrix-table th {{ background-color: #1e3a8a; color: white; }}
                .header {{ background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); margin-bottom: 20px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>📈 Live Model Performance & Accuracy Telemetry</h2>
                <p><b>Total Resolved Feedback Volume:</b> {total} transactions evaluated asynchronously</p>
            </div>
            <div class="grid">
                <div class="card"><h3>🎯 Accuracy</h3><p>{accuracy*100:.2f}%</p></div>
                <div class="card"><h3>🔍 Precision</h3><p>{precision*100:.2f}%</p></div>
                <div class="card"><h3>📢 Recall (Sensitivity)</h3><p>{recall*100:.2f}%</p></div>
                <div class="card f1"><h3>🧪 F1-Score</h3><p>{f1_score*100:.2f}%</p></div>
            </div>
            
            <h3 style="margin-top: 40px; color: #1e3a8a;">Confusion Matrix Block</h3>
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th>Total Evaluated: {total}</th>
                        <th>Actual Genuine (0)</th>
                        <th>Actual Fraud (1)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="font-weight:bold; background-color: #f9fafb;">Predicted Approved (False)</td>
                        <td style="color: #10b981; font-weight: bold;">TN: {tn}</td>
                        <td style="color: #ef4444; font-weight: bold;">FN: {fn} (Missed Fraud!)</td>
                    </tr>
                    <tr>
                        <td style="font-weight:bold; background-color: #f9fafb;">Predicted Flagged (True)</td>
                        <td style="color: #f59e0b; font-weight: bold;">FP: {fp}</td>
                        <td style="color: #10b981; font-weight: bold;">TP: {tp} (Caught!)</td>
                    </tr>
                </tbody>
            </table>
        </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    # 🟢 FIXED: Hardcoded reload exclusion straight into the python trigger path
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True, reload_excludes=[".venv/*", "**/site-packages/*"])
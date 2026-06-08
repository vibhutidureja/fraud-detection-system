# 📡 Real-Time Fraud Detection Engine with MLOps Telemetry & Drift Monitoring

An end-to-end, high-throughput financial fraud detection system built using **FastAPI** and an optimized **XGBoost Classifier**. The engine is designed with production-grade monitoring capabilities, featuring real-time evaluation tracking (Confusion Matrix counters) and statistical feature data drift telemetry.

---

## 🚀 Core Features

* **Real-Time Inference Pipeline:** High-performance REST API endpoints designed for sub-millisecond transaction scoring and anomaly classification.
* **Live Accuracy Telemetry Dashboard (`/monitoring/accuracy`):** Asynchronous simulation of bank feedback loops calculating **Live Accuracy, Precision, Recall, and F1-Score** dynamically.
* **Interactive Confusion Matrix Block:** Direct web UI mapping of **True Negatives (TN)** and **False Negatives (FN)** to instantly observe missed fraud leakages (Slipped Frauds).
* **Statistical Feature Drift Vector Monitor (`/monitoring/drift`):** Tracks live distribution variations of streaming transaction vectors (`v1_distance`, `v2_velocity`, `v3_frequency`) against the baseline training means.

---

## 🛠️ Tech Stack & Architecture

* **Backend Framework:** FastAPI, Uvicorn (Asynchronous ASGI server)
* **Machine Learning Engine:** XGBoost Classifier, Scikit-Learn, Joblib
* **Data Monitoring State:** Thread-Safe Local Buffer Memory (Simulating live Redis state)
* **Performance Validation:** Locust (Load Testing Framework)

---

## 📦 Project Structure

```text
├── app.py                  # Main FastAPI Application & Telemetry Dashboards
├── test_drift.py           # Ingestion Script simulating live production streams
├── train.py                # Model training script using XGBoost
├── schema.py               # Pydantic validation schemas for transaction payloads
├── fraud_xgb_model.pkl     # Serialized production-ready XGBoost model
├── requirements.txt        # Python dependency manifest
└── README.md               # Professional project documentation

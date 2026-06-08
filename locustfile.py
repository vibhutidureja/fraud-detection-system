# locustfile.py
from locust import HttpUser, task, between
import random

class FraudEngineLoadTester(HttpUser):
    # Simulates users waiting between 0.5 to 2 seconds before firing a transaction
    wait_time = between(0.5, 2.0)

    @task(5)
    def send_legitimate_transaction(self):
        """Generates realistic normal features matching standard clusters."""
        txn_id = f"TXN_{random.randint(100000, 999999)}"
        usr_id = f"USER_{random.randint(100, 999)}"
        
        payload = {
            "transaction_id": txn_id,
            "user_id": usr_id,
            "amount": round(random.uniform(10.0, 150.0), 2),
            # Realistic clusters for normal Kaggle PCA transactions
            "v1_distance": round(random.normalvariate(0.0, 1.0), 4),
            "v2_velocity": round(random.normalvariate(0.0, 1.0), 4),
            "v3_frequency": round(random.normalvariate(0.0, 1.2), 4)
        }
        self.client.post("/predict", json=payload)

    @task(1)
    def send_anomaly_transaction(self):
        """Simulates intentional outliers to feed the data drift telemetry matrix."""
        txn_id = f"TXN_ALERT_{random.randint(100000, 999999)}"
        usr_id = f"USER_SUSPECT_{random.randint(100, 999)}"
        
        payload = {
            "transaction_id": txn_id,
            "user_id": usr_id,
            "amount": round(random.uniform(500.0, 5000.0), 2),
            # Shifted means to intentionally trigger monitoring drift detections
            "v1_distance": round(random.normalvariate(3.5, 1.5), 4),
            "v2_velocity": round(random.normalvariate(-4.0, 2.0), 4),
            "v3_frequency": round(random.normalvariate(5.0, 1.0), 4)
        }
        self.client.post("/predict", json=payload)
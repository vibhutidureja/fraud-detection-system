# schema.py
from pydantic import BaseModel, Field

class TransactionInput(BaseModel):
    transaction_id: str = Field(..., json_schema_extra={"examples": ["TXN_983742"]})
    user_id: str = Field(..., json_schema_extra={"examples": ["USER_404"]})
    amount: float = Field(..., gt=0, json_schema_extra={"examples": [120.50]})
    v1_distance: float = Field(..., json_schema_extra={"examples": [-1.3598]})
    v2_velocity: float = Field(..., json_schema_extra={"examples": [-0.0727]})
    v3_frequency: float = Field(..., json_schema_extra={"examples": [2.5363]})

class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    status: str
class FeedbackInput(BaseModel):
    transaction_id: str
    actual_label: int = Field(..., description="0 for Genuine, 1 for Fraud")
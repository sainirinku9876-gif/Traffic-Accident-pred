"""
FastAPI backend for Traffic Accident Prediction
Run: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from utils.config import config
from utils.model import LSTMAccidentPredictor, get_risk_level
from utils.data import preprocess_data
import uvicorn

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Traffic Accident Prediction API",
    description="Deep Learning model for predicting road accident probability",
    version="1.0.0"
)

# Global model instance
predictor = None

class PredictionInput(BaseModel):
    location: str
    hour: int  # 0-23
    day: str
    weather: str
    traffic_density: str

class PredictionOutput(BaseModel):
    probability: float
    risk_level: str
    confidence: float
    message: str

@app.on_event("startup")
async def load_model():
    """Load model on startup."""
    global predictor
    try:
        predictor = LSTMAccidentPredictor()
        predictor.load_model()
        logger.info("✅ Model loaded successfully")
    except Exception as e:
        logger.error(f"❌ Failed to load model: {str(e)}")
        raise HTTPException(status_code=500, detail="Model loading failed")

@app.get("/")
async def root():
    return {"message": "Traffic Accident Prediction API", "status": "ready"}

@app.post("/predict", response_model=PredictionOutput)
async def predict_accident(input_data: PredictionInput):
    """
    Predict accident probability based on traffic conditions.
    
    Example:
    
```json
    {
        "location": "Highway",
        "hour": 18,
        "day": "Friday",
        "weather": "Rainy",
        "traffic_density": "High"
    }
    
```
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Create DataFrame for preprocessing
        df = pd.DataFrame([input_data.dict()])
        # Reuse training preprocessing pipeline that expects target column.
        df["accident"] = 0
        
        # Get encoders and scaler
        encoders_path = config.get().model.smote_path.replace('smote.joblib', 'encoders.joblib')
        label_encoders = joblib.load(encoders_path)
        scaler = joblib.load(config.get().model.scaler_path)
        
        # Preprocess input
        df_processed, _, _ = preprocess_data(df, save_scaler=False, save_encoders=False)
        feature_cols = config.get().features.categorical + config.get().features.numerical
        X = df_processed[feature_cols].values
        
        # Predict
        probability = float(predictor.predict(X))
        risk_level = get_risk_level(probability)
        
        # Risk messages
        risk_messages = {
            "Low": "Safe driving conditions. Normal precautions recommended.",
            "Medium": "Moderate risk detected. Drive cautiously and maintain extra distance.",
            "High": "High accident risk! Reduce speed, increase following distance, and stay alert."
        }
        
        return PredictionOutput(
            probability=round(probability, 4),
            risk_level=risk_level,
            confidence=round(float(probability), 4),
            message=risk_messages.get(risk_level, "Assessment completed.")
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": predictor is not None}

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=config.get().api.host,
        port=config.get().api.port,
        reload=True
    )

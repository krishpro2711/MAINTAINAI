
import os
import joblib
import numpy as np
import tensorflow as tf

from fastapi import FastAPI
from .schemas import SensorData


# --------------------------------------------------
# Load trained model and scaler
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "maintainai_ann.keras"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "models", "scaler.joblib"
)

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# --------------------------------------------------
# Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="MaintainAI ML Service",
    description="Machine failure prediction using ANN",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "MaintainAI ML Service is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(data: SensorData):

    input_data = np.array([[
        data.air_temperature,
        data.process_temperature,
        data.rotational_speed,
        data.torque,
        data.tool_wear
    ]], dtype=np.float32)

    # Apply the same scaling used during training
    scaled_data = scaler.transform(input_data)

    # Get failure probability
    probability = float(
        model.predict(scaled_data, verbose=0)[0][0]
    )

    # Classification threshold
    prediction = int(probability >= 0.5)

    if prediction == 1:
        status = "Failure Risk Detected"
    else:
        status = "No Failure Risk Detected"

    return {
        "failure_probability": round(probability, 4),
        "prediction": prediction,
        "status": status
    }

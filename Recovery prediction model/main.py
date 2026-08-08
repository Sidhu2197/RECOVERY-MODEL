import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Recovery Prediction API",
    description="Predicts a recovery score based on sleep, heart rate, workout intensity, muscle soreness, and hydration.",
    version="1.0.0",
)

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), "recovery_model.pkl")
model = joblib.load(model_path)


class RecoveryRequest(BaseModel):
    sleep_hours: float
    resting_heart_rate: int
    previous_workout_intensity: int
    muscle_soreness: int
    water_intake_liters: float


@app.get("/")
def health_check():
    return {"status": "ok", "model": "Recovery Prediction API"}


@app.post("/predict_recovery")
def predict_recovery_score(data: RecoveryRequest):
    input_data = pd.DataFrame([{
        "sleep_hours": data.sleep_hours,
        "resting_heart_rate": data.resting_heart_rate,
        "previous_workout_intensity": data.previous_workout_intensity,
        "muscle_soreness": data.muscle_soreness,
        "water_intake_liters": data.water_intake_liters,
    }])

    prediction = model.predict(input_data)
    return {"predicted_recovery_score": round(float(prediction[0]), 2)}

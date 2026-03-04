from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd

app =FastAPI()

model = joblib.load("fraud_detection_model.pkl")

@app.get("/")
def home():
    return {"message": "fraud detection API is running"}

@app.post("/predict")
def predict(data : dict):
    try:
        df = pd.DataFrame([data])
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]
        
        return {
            "prediction": int(prediction),
            "probability": float(probability)
        }
    except Exception as e:
        return {"error": str(e)}
            
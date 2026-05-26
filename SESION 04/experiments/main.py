from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Cargar modelo
model = joblib.load("../model/model.pkl")
model_version = "1.0"  # Debe coincidir con MLflow

@app.get("/health")
def health():
    return {"status": "ok", "model_version": model_version}

@app.post("/v1/predict")
def predict(features: dict):
    X = np.array([list(features.values())])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    return {"prediction": int(pred), "probability": float(prob[1])}
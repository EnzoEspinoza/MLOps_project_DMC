import mlflow
import pandas as pd
import joblib

mlflow.set_tracking_uri("http://localhost:5000")

# Cargar desde Production
model_uri = f"models:/credit-risk-model/Production"
loaded_model = mlflow.sklearn.load_model(model_uri)

# Hacer predicción
# Muestra con features reales del dataset
sample = pd.DataFrame([{
    "age": 35, "income": 55000.0, "credit_score": 680,
    "education": "master", "employment_type": "full_time"
}])
feature_names = joblib.load("model/feature_names.pkl")
sample = pd.get_dummies(sample).reindex(columns=feature_names, fill_value=0)
pred = loaded_model.predict(sample)
prob = loaded_model.predict_proba(sample)
print(f"Prediction: {pred[0]}, Probability: {prob[0]}")

# Guardar para la API
import os
os.makedirs("model", exist_ok=True)
joblib.dump(loaded_model, "model/model.pkl")
print("Modelo de produccion guardado en model/model.pkl")
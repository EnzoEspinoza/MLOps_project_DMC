import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path

# Cargar dataset de credit risk
df = pd.read_csv("credit_risk_dataset.csv")
print(f"Dataset: {df.shape[0]} registros, {df.shape[1]} columnas")

# Preparar features (one-hot encoding para categóricas)
X = pd.get_dummies(df.drop("default", axis=1))
y = df["default"]

# Entrenar modelo
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X, y)
print(f"Accuracy: {model.score(X, y):.3f}")
print(f"Features: {list(X.columns)}")

# Guardar modelo y nombres de features
Path("model").mkdir(exist_ok=True)
joblib.dump(model, "model/model.pkl")
joblib.dump(list(X.columns), "model/feature_names.pkl")
print("✓ Modelo guardado en model/model.pkl")
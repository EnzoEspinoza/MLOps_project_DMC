import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
import joblib
import os


def train_model(data_path="data/credit_risk_dataset.csv", model_dir="model"):
    """Entrena el modelo base de riesgo crediticio."""
    print("=" * 60)
    print("ENTRENAMIENTO DEL MODELO BASE")
    print("=" * 60)

    # Cargar datos
    df = pd.read_csv(data_path)
    print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")

    # Preparar features y target
    target = "default"
    X = df.drop(columns=[target])
    y = df[target]

    # One-hot encoding para variables categoricas
    X = pd.get_dummies(X)

    # Guardar nombres de features
    feature_names = X.columns.tolist()
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(feature_names, os.path.join(model_dir, "feature_names.pkl"))
    print(f"Features guardadas: {len(feature_names)} columnas")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # Entrenar modelo
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluar
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auc_roc": roc_auc_score(y_test, y_proba),
    }

    print("\nMetricas del modelo base:")
    for name, value in metrics.items():
        print(f"  {name:<12}: {value:.4f}")

    # Guardar modelo
    model_path = os.path.join(model_dir, "model.pkl")
    joblib.dump(model, model_path)
    print(f"\nModelo guardado en: {model_path}")

    return model, feature_names, metrics


if __name__ == "__main__":
    train_model()
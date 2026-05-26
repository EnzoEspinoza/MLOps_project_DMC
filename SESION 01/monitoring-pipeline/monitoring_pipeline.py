# monitoring_pipeline.py
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from drift_detector import detect_drift, print_drift_report
from metrics_calculator import (
    calculate_model_metrics, calculate_business_metrics,
    print_metrics_report
)


# Umbrales de monitoreo
THRESHOLDS = {
    "auc_min": 0.70,
    "f1_min": 0.50,
    "psi_max": 0.20,
    "ks_alpha": 0.05,
}


def load_model(model_dir="model"):
    """Carga el modelo y los nombres de features."""
    model = joblib.load(os.path.join(model_dir, "model.pkl"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
    return model, feature_names


def preprocess_batch(batch_df, feature_names, target="default"):
    """Preprocesa un lote para que coincida con las features del modelo."""
    X = batch_df.drop(columns=[target], errors="ignore")
    y = batch_df[target] if target in batch_df.columns else None

    # One-hot encoding
    X = pd.get_dummies(X)

    # Alinear columnas con las del modelo
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names]

    return X, y


def train_model_from_data(X_train, y_train):
    """Entrena un nuevo modelo con los datos proporcionados."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def run_monitoring(batch_path, batch_id, reference_path="data/credit_risk_dataset.csv",
                   model_dir="model", log_path="logs/monitoring_log.csv"):
    """
    Ejecuta el pipeline de monitoreo para un lote.

    Returns:
        dict: resultados del monitoreo
    """
    print(f"\n{'='*60}")
    print(f"MONITOREO - BATCH {batch_id}")
    print(f"{'='*60}")

    # 1. Cargar modelo y datos
    model, feature_names = load_model(model_dir)
    batch_df = pd.read_csv(batch_path)
    reference_df = pd.read_csv(reference_path)

    print(f"Lote cargado: {len(batch_df)} muestras")

    # 2. Preprocesar
    X_batch, y_batch = preprocess_batch(batch_df, feature_names)

    # 3. Predicciones
    y_pred = model.predict(X_batch)
    y_proba = model.predict_proba(X_batch)[:, 1]

    # 4. Detectar drift
    numerical_features = reference_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    if "default" in numerical_features:
        numerical_features.remove("default")

    drift_results = detect_drift(
        reference_df, batch_df, numerical_features,
        psi_threshold=THRESHOLDS["psi_max"],
        ks_alpha=THRESHOLDS["ks_alpha"]
    )
    print_drift_report(drift_results)

    # 5. Calcular metricas
    model_metrics = calculate_model_metrics(y_batch, y_pred, y_proba)
    business_metrics = calculate_business_metrics(y_batch, y_pred)
    print_metrics_report(model_metrics, business_metrics)

    # 6. Decision de reentrenamiento
    needs_retrain = False
    retrain_reasons = []

    if drift_results["drift_detected"]:
        needs_retrain = True
        retrain_reasons.append("Drift detectado")

    if model_metrics["auc_roc"] < THRESHOLDS["auc_min"]:
        needs_retrain = True
        retrain_reasons.append(f"AUC ({model_metrics['auc_roc']:.4f}) < {THRESHOLDS['auc_min']}")

    if model_metrics["f1"] < THRESHOLDS["f1_min"]:
        needs_retrain = True
        retrain_reasons.append(f"F1 ({model_metrics['f1']:.4f}) < {THRESHOLDS['f1_min']}")

    # 7. Reentrenar si es necesario
    if needs_retrain:
        print(f"\n*** REENTRENAMIENTO ACTIVADO ***")
        print(f"Razones: {'; '.join(retrain_reasons)}")

        # Combinar datos originales con el lote nuevo
        X_ref, y_ref = preprocess_batch(reference_df, feature_names)
        X_combined = pd.concat([X_ref, X_batch], ignore_index=True)
        y_combined = pd.concat([y_ref, y_batch], ignore_index=True)

        # Entrenar nuevo modelo
        new_model = train_model_from_data(X_combined, y_combined)

        # Evaluar nuevo modelo en el batch actual
        y_pred_new = new_model.predict(X_batch)
        y_proba_new = new_model.predict_proba(X_batch)[:, 1]
        new_metrics = calculate_model_metrics(y_batch, y_pred_new, y_proba_new)

        print(f"\nMetricas post-reentrenamiento:")
        for name, value in new_metrics.items():
            old_val = model_metrics[name]
            diff = value - old_val
            arrow = "↑" if diff > 0 else "↓"
            print(f"  {name:<12}: {value:.4f} ({arrow} {abs(diff):.4f})")

        # Guardar nuevo modelo
        joblib.dump(new_model, os.path.join(model_dir, "model.pkl"))
        print(f"Nuevo modelo guardado.")
    else:
        print(f"\nModelo estable. No se requiere reentrenamiento.")

    # 8. Registrar en log
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "batch_id": batch_id,
        "n_samples": len(batch_df),
        "auc_roc": model_metrics["auc_roc"],
        "f1": model_metrics["f1"],
        "drift_detected": drift_results["drift_detected"],
        "n_drifted_features": drift_results["summary"]["drifted_count"],
        "retrained": needs_retrain,
        "approval_rate": business_metrics["approval_rate"],
        "default_rate": business_metrics["actual_default_rate"],
        "net_revenue": business_metrics["net_revenue"],
    }

    log_df = pd.DataFrame([log_entry])
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        log_df = pd.concat([existing, log_df], ignore_index=True)
    log_df.to_csv(log_path, index=False)

    return {
        "batch_id": batch_id,
        "model_metrics": model_metrics,
        "business_metrics": business_metrics,
        "drift_results": drift_results,
        "retrained": needs_retrain,
    }
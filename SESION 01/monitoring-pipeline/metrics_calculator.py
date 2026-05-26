# metrics_calculator.py
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)


def calculate_model_metrics(y_true, y_pred, y_proba):
    """
    Calcula metricas tecnicas del modelo.

    Returns:
        dict: metricas del modelo
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_true, y_proba),
    }
    return metrics


def calculate_business_metrics(y_true, y_pred, loan_amounts=None):
    """
    Calcula metricas de impacto de negocio.

    Args:
        y_true: etiquetas reales (1=default, 0=no default)
        y_pred: predicciones del modelo
        loan_amounts: montos de prestamo (opcional)

    Returns:
        dict: metricas de negocio
    """
    if loan_amounts is None:
        loan_amounts = np.full(len(y_true), 10000)  # Monto promedio por defecto

    # Aprobados = prediccion de NO default (y_pred == 0)
    approved_mask = y_pred == 0

    total = len(y_true)
    approved = approved_mask.sum()
    approval_rate = approved / total if total > 0 else 0

    # Default rate general vs default rate entre aprobados
    actual_default_rate = y_true.mean()
    approved_defaults = y_true[approved_mask].sum() if approved > 0 else 0
    approved_default_rate = approved_defaults / approved if approved > 0 else 0

    # Metricas financieras
    interest_rate = 0.12  # 12% tasa de interes
    approved_amounts = loan_amounts[approved_mask]
    expected_revenue = approved_amounts.sum() * interest_rate
    lost_to_default = loan_amounts[approved_mask & (y_true == 1)].sum()
    net_revenue = expected_revenue - lost_to_default

    metrics = {
        "approval_rate": approval_rate,
        "actual_default_rate": actual_default_rate,
        "approved_default_rate": approved_default_rate,
        "expected_revenue": expected_revenue,
        "lost_to_default": lost_to_default,
        "net_revenue": net_revenue,
    }
    return metrics


def print_metrics_report(model_metrics, business_metrics):
    """Imprime un reporte formateado de todas las metricas."""
    print("\n--- Metricas del Modelo ---")
    for name, value in model_metrics.items():
        print(f"  {name:<12}: {value:.4f}")

    print("\n--- Metricas de Negocio ---")
    print(f"  {'Tasa aprobacion':<25}: {business_metrics['approval_rate']:.2%}")
    print(f"  {'Default rate general':<25}: {business_metrics['actual_default_rate']:.2%}")
    print(f"  {'Default rate aprobados':<25}: {business_metrics['approved_default_rate']:.2%}")
    print(f"  {'Revenue esperado':<25}: ${business_metrics['expected_revenue']:,.2f}")
    print(f"  {'Perdida por default':<25}: ${business_metrics['lost_to_default']:,.2f}")
    print(f"  {'Revenue neto':<25}: ${business_metrics['net_revenue']:,.2f}")
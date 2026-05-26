import numpy as np
from scipy import stats


def calculate_psi(reference, current, n_bins=10):
    """
    Calcula el Population Stability Index (PSI).

    Args:
        reference: array con datos de referencia
        current: array con datos actuales
        n_bins: numero de bins para discretizar

    Returns:
        float: valor del PSI
    """
    # Crear bins basados en percentiles del conjunto de referencia
    percentiles = np.linspace(0, 100, n_bins + 1)
    bins = np.percentile(reference, percentiles)
    bins[0] = -np.inf
    bins[-1] = np.inf

    # Calcular proporciones por bin
    ref_counts = np.histogram(reference, bins=bins)[0]
    cur_counts = np.histogram(current, bins=bins)[0]

    # Convertir a proporciones con suavizado
    smoothing = 1e-6
    ref_proportions = (ref_counts + smoothing) / (ref_counts.sum() + smoothing * n_bins)
    cur_proportions = (cur_counts + smoothing) / (cur_counts.sum() + smoothing * n_bins)

    # Calcular PSI
    psi = np.sum(
        (cur_proportions - ref_proportions) * np.log(cur_proportions / ref_proportions)
    )

    return psi

def calculate_ks(reference, current):
    """
    Calcula el test de Kolmogorov-Smirnov entre dos distribuciones.

    Args:
        reference: array con datos de referencia
        current: array con datos actuales

    Returns:
        tuple: (d_statistic, p_value)
    """
    d_stat, p_value = stats.ks_2samp(reference, current)
    return d_stat, p_value


def detect_drift(reference_df, current_df, numerical_features,
                  psi_threshold=0.20, ks_alpha=0.05):
    """
    Detecta drift en todas las features numericas usando PSI y KS.

    Args:
        reference_df: DataFrame de referencia
        current_df: DataFrame actual
        numerical_features: lista de features numericas
        psi_threshold: umbral para PSI
        ks_alpha: nivel de significancia para KS

    Returns:
        dict: resultados del analisis de drift
    """
    results = {
        "features": {},
        "drift_detected": False,
        "drifted_features": [],
        "summary": {}
    }

    for feature in numerical_features:
        if feature not in reference_df.columns or feature not in current_df.columns:
            continue

        ref_values = reference_df[feature].dropna().values
        cur_values = current_df[feature].dropna().values

        if len(ref_values) == 0 or len(cur_values) == 0:
            continue

        # Calcular PSI
        psi = calculate_psi(ref_values, cur_values)

        # Calcular KS
        ks_stat, ks_pvalue = calculate_ks(ref_values, cur_values)

        # Determinar si hay drift
        psi_drift = psi > psi_threshold
        ks_drift = ks_pvalue < ks_alpha
        has_drift = psi_drift or ks_drift

        results["features"][feature] = {
            "psi": psi,
            "psi_drift": psi_drift,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pvalue,
            "ks_drift": ks_drift,
            "drift": has_drift
        }

        if has_drift:
            results["drifted_features"].append(feature)

    results["drift_detected"] = len(results["drifted_features"]) > 0
    results["summary"] = {
        "total_features": len(results["features"]),
        "drifted_count": len(results["drifted_features"]),
        "drift_detected": results["drift_detected"]
    }

    return results


def print_drift_report(results):
    """Imprime un reporte formateado de los resultados de drift."""
    print("\n--- Reporte de Drift ---")
    print(f"{'Feature':<25} {'PSI':>8} {'PSI Drift':>10} {'KS Stat':>8} {'KS p-val':>10} {'Drift':>6}")
    print("-" * 72)

    for feature, data in results["features"].items():
        psi_flag = "SI" if data["psi_drift"] else "no"
        drift_flag = "** SI **" if data["drift"] else "no"
        print(f"{feature:<25} {data['psi']:>8.4f} {psi_flag:>10} {data['ks_statistic']:>8.4f} {data['ks_pvalue']:>10.4f} {drift_flag:>6}")

    summary = results["summary"]
    print(f"\nResumen: {summary['drifted_count']}/{summary['total_features']} features con drift")
    if results["drift_detected"]:
        print(f"Features afectadas: {', '.join(results['drifted_features'])}")
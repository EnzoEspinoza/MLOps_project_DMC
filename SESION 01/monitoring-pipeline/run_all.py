# run_all.py
import os
from trainer import train_model
from generate_batches import generate_batches
from monitoring_pipeline import run_monitoring


def main():
    print("#" * 60)
    print("  PIPELINE COMPLETO DE MONITOREO Y REENTRENAMIENTO")
    print("#" * 60)

    # Paso 1: Entrenar modelo base
    print("\n[FASE 1] Entrenamiento del modelo base...")
    train_model()

    # Paso 2: Generar lotes
    print("\n[FASE 2] Generacion de lotes de datos...")
    generate_batches()

    # Paso 3: Monitoreo batch por batch
    print("\n[FASE 3] Monitoreo secuencial de lotes...")
    results = []
    batch_dir = "data/batches"
    n_batches = 6

    for i in range(n_batches):
        batch_path = os.path.join(batch_dir, f"batch_{i}.csv")
        result = run_monitoring(batch_path, batch_id=i)
        results.append(result)

    # Tabla resumen
    print("\n" + "=" * 80)
    print("RESUMEN FINAL")
    print("=" * 80)
    print(f"{'Batch':<8} {'AUC':>8} {'F1':>8} {'Drift':>8} {'Retrain':>10} {'Net Rev':>12}")
    print("-" * 58)

    for r in results:
        bid = r["batch_id"]
        auc = r["model_metrics"]["auc_roc"]
        f1 = r["model_metrics"]["f1"]
        drift = "SI" if r["drift_results"]["drift_detected"] else "no"
        retrain = "SI" if r["retrained"] else "no"
        net_rev = r["business_metrics"]["net_revenue"]
        print(f"  {bid:<6} {auc:>8.4f} {f1:>8.4f} {drift:>8} {retrain:>10} ${net_rev:>10,.2f}")

    print("\nPipeline completado exitosamente.")


if __name__ == "__main__":
    main()
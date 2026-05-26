# generate_batches.py
import pandas as pd
import numpy as np
import os


def generate_batches(data_path="data/credit_risk_dataset.csv", output_dir="data/batches", n_batches=6, batch_size=500):
    """Genera lotes de datos: 3 estables + 3 con drift progresivo."""
    print("=" * 60)
    print("GENERACION DE LOTES DE DATOS")
    print("=" * 60)

    df = pd.read_csv(data_path)
    os.makedirs(output_dir, exist_ok=True)

    # Identificar columnas numericas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    target = "default"
    if target in numeric_cols:
        numeric_cols.remove(target)

    drift_factors = [0.0, 0.0, 0.0, 0.3, 0.6, 0.9]

    for i in range(n_batches):
        # Muestrear del dataset original
        batch = df.sample(n=batch_size, random_state=42 + i).copy()
        drift_factor = drift_factors[i]

        if drift_factor > 0:
            # Aplicar drift a columnas numericas
            for col in numeric_cols:
                noise = np.random.normal(
                    loc=drift_factor * batch[col].std(),
                    scale=drift_factor * batch[col].std() * 0.5,
                    size=len(batch)
                )
                batch[col] = batch[col] + noise

            # Concept drift: modificar relacion con target
            if drift_factor >= 0.6:
                flip_mask = np.random.random(len(batch)) < drift_factor * 0.3
                batch.loc[flip_mask, target] = 1 - batch.loc[flip_mask, target]

        # Guardar lote
        batch_path = os.path.join(output_dir, f"batch_{i}.csv")
        batch.to_csv(batch_path, index=False)

        default_rate = batch[target].mean()
        drift_label = "ESTABLE" if drift_factor == 0 else f"DRIFT ({drift_factor})"
        print(f"  Batch {i}: {len(batch)} muestras | {drift_label:<16} | Default rate: {default_rate:.3f}")

    print(f"\n{n_batches} lotes generados en: {output_dir}/")


if __name__ == "__main__":
    generate_batches()
# visualize.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def visualize_evolution(log_path="logs/monitoring_log.csv"):
    """Genera graficas de la evolucion del pipeline."""
    if not os.path.exists(log_path):
        print(f"Error: No se encontro {log_path}")
        print("Ejecuta run_all.py primero.")
        return

    log = pd.read_csv(log_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Evolucion del Pipeline de Monitoreo", fontsize=16, fontweight="bold")

    batches = log["batch_id"].values
    retrain_mask = log["retrained"].values

    # 1. AUC-ROC por batch
    ax1 = axes[0, 0]
    ax1.plot(batches, log["auc_roc"], "o-", color="#00D4AA", linewidth=2, markersize=8, label="AUC-ROC")
    ax1.axhline(y=0.70, color="#F96167", linestyle="--", linewidth=1, label="Umbral (0.70)")

    # Marcar reentrenamientos
    retrain_batches = batches[retrain_mask == True]
    retrain_auc = log["auc_roc"].values[retrain_mask == True]
    ax1.scatter(retrain_batches, retrain_auc, color="#F96167", s=100, zorder=5,
               marker="v", label="Reentrenamiento")

    ax1.set_title("AUC-ROC por Batch")
    ax1.set_xlabel("Batch")
    ax1.set_ylabel("AUC-ROC")
    ax1.legend()
    ax1.set_ylim(0.5, 1.0)
    ax1.grid(True, alpha=0.3)

    # 2. Features con drift por batch (usando n_drifted_features)
    ax2 = axes[0, 1]
    colors_bar = ["#F96167" if d > 0 else "#00D4AA" for d in log["n_drifted_features"]]
    ax2.bar(batches, log["n_drifted_features"], color=colors_bar, alpha=0.8)
    ax2.set_title("Features con Drift por Batch")
    ax2.set_xlabel("Batch")
    ax2.set_ylabel("Numero de Features")
    ax2.grid(True, alpha=0.3)

    # 3. Default rate por batch
    ax3 = axes[1, 0]
    colors_default = ["#F96167" if d > 0.25 else "#FF9500" if d > 0.20 else "#00D4AA"
                      for d in log["default_rate"]]
    ax3.bar(batches, log["default_rate"], color=colors_default, alpha=0.8)
    ax3.set_title("Default Rate por Batch")
    ax3.set_xlabel("Batch")
    ax3.set_ylabel("Default Rate")
    ax3.grid(True, alpha=0.3)

    # 4. Revenue neto por batch
    ax4 = axes[1, 1]
    colors_rev = ["#34C759" if r > 0 else "#F96167" for r in log["net_revenue"]]
    ax4.bar(batches, log["net_revenue"], color=colors_rev, alpha=0.8)
    ax4.axhline(y=0, color="white", linestyle="-", linewidth=0.5)
    ax4.set_title("Revenue Neto por Batch")
    ax4.set_xlabel("Batch")
    ax4.set_ylabel("Revenue ($)")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("logs/monitoring_dashboard.png", dpi=150, bbox_inches="tight",
              facecolor="#0a0e17", edgecolor="none")
    print("Dashboard guardado en: logs/monitoring_dashboard.png")
    plt.show()


if __name__ == "__main__":
    visualize_evolution()
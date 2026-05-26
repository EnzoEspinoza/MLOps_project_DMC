import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

# Buscar el mejor modelo
experiment = mlflow.get_experiment_by_name("credit-risk")
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.auc_roc DESC"],
    max_results=1
)

best_run_id = runs.iloc[0]["run_id"]
model_name = "credit-risk-model"

# Registrar modelo
result = mlflow.register_model(
    model_uri=f"runs:/{best_run_id}/model",
    name=model_name
)
print(f"Registrado: {result.name} v{result.version}")

# Transición a Staging
client.transition_model_version_stage(
    name=model_name, version=result.version, stage="Staging"
)
print(f"v{result.version} -> Staging")

# Después de validar, promover a Production
client.transition_model_version_stage(
    name=model_name, version=result.version, stage="Production"
)
print(f"v{result.version} -> Production")
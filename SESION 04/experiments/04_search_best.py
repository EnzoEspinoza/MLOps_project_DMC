import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
experiment = mlflow.get_experiment_by_name("credit-risk")

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.auc_roc DESC"],
    max_results=5
)

print("=== Top 5 Runs ===")
print(runs[["run_id", "metrics.auc_roc", "metrics.f1_score", "tags.mlflow.runName"]])

best_run = runs.iloc[0]
print(f"\nMejor modelo: {best_run['tags.mlflow.runName']}")
print(f"AUC: {best_run['metrics.auc_roc']:.4f}")
print(f"Run ID: {best_run['run_id']}")
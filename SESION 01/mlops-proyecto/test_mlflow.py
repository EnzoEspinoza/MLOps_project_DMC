import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("test-setup")

with mlflow.start_run(run_name="verificacion-setup"):
    mlflow.log_param("test_param", "hello")
    mlflow.log_metric("test_metric", 1.0)
    print(f"Run ID: {mlflow.active_run().info.run_id}")
    print("MLflow local configurado correctamente!")
    print("Ver en: http://localhost:5000")
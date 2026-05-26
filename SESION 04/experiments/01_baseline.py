import mlflow
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("credit-risk")

df = pd.read_csv("credit_risk_dataset.csv")
X = pd.get_dummies(df.drop("default", axis=1))
y = df["default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="baseline-logistic"):
    mlflow.log_param("algorithm", "logistic_regression")
    mlflow.log_param("C", 1.0)
    mlflow.log_param("max_iter", 100)

    model = LogisticRegression(C=1.0, max_iter=100)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    mlflow.log_metric("auc_roc", roc_auc_score(y_test, y_prob))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred))
    mlflow.log_metric("recall", recall_score(y_test, y_pred))

    mlflow.sklearn.log_model(model, "model")

    # Guardar feature names para serving
    import os, joblib
    os.makedirs("model", exist_ok=True)
    joblib.dump(list(X.columns), "model/feature_names.pkl")

    print(f"AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")
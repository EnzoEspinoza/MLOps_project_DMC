import mlflow
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.linear_model import LogisticRegression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import json

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("credit-risk")

df = pd.read_csv("credit_risk_dataset.csv")
X = pd.get_dummies(df.drop("default", axis=1))
y = df["default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="logistic-with-artifacts"):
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

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm).plot(ax=ax)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.4f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curve"); ax.legend()
    mlflow.log_figure(fig, "roc_curve.png")
    plt.close()

    # Feature importance as JSON
    importance = dict(zip([f"f{i}" for i in range(10)], model.coef_[0].tolist()))
    with open("feature_importance.json", "w") as f:
        json.dump(importance, f, indent=2)
    mlflow.log_artifact("feature_importance.json")

    mlflow.sklearn.log_model(model, "model")
    print(f"Run ID: {mlflow.active_run().info.run_id}")
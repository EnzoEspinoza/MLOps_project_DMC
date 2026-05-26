import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("credit-risk")

df = pd.read_csv("credit_risk_dataset.csv")
X = pd.get_dummies(df.drop("default", axis=1))
y = df["default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = [
    {"name": "logistic", "model": LogisticRegression(C=1.0, max_iter=100)},
    {"name": "rf-100", "model": RandomForestClassifier(n_estimators=100, random_state=42)},
    {"name": "rf-200-d10", "model": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)},
    {"name": "xgb-baseline", "model": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="logloss")},
    {"name": "xgb-tuned", "model": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42, eval_metric="logloss")},
]

for m in models:
    with mlflow.start_run(run_name=m["name"]):
        model = m["model"]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        mlflow.log_params(model.get_params())
        mlflow.log_metric("auc_roc", roc_auc_score(y_test, y_prob))
        mlflow.log_metric("f1_score", f1_score(y_test, y_pred))
        mlflow.sklearn.log_model(model, "model")
        print(f"{m['name']}: AUC={roc_auc_score(y_test, y_prob):.4f}")
import mlflow
from xgboost import XGBClassifier
import pandas as pd
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("credit-risk")

# Habilitar autolog ANTES de entrenar
mlflow.autolog()

df = pd.read_csv("credit_risk_dataset.csv")
X = pd.get_dummies(df.drop("default", axis=1))
y = df["default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="autolog-xgb"):
    model = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, eval_metric="logloss")
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    mlflow.set_tag("team", "mlops-curso")
    mlflow.set_tag("environment", "local")

mlflow.autolog(disable=True)
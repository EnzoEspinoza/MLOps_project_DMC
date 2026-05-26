import mlflow
import mlflow.sklearn
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

def train_model(
    X_train, y_train,
    params: Dict[str, Any],
    experiment_name: str = "credit-risk"
) -> XGBClassifier:
    """Entrena modelo con tracking en MLflow local."""
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="xgboost-training"):
        mlflow.log_params(params)

        model = XGBClassifier(**params)
        model.fit(X_train, y_train)

        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="roc_auc"
        )
        mlflow.log_metric("cv_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_auc_std", cv_scores.std())

        mlflow.sklearn.log_model(model, "model")
        logger.info(
            f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})"
        )

    return model
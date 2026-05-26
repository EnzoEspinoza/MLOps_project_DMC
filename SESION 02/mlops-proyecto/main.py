from src.data.ingestion import load_data
from src.features.engineering import FeatureEngineer
from src.models.train import train_model
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import pandas as pd
import logging
import yaml
import joblib

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("pipeline")

def run_pipeline():
    # Load config
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)

    # Generate sample data (replace with real data loading)
    X, y = make_classification(n_samples=1000, n_features=5, random_state=42)
    df = pd.DataFrame(
        X,
        columns=["age", "income", "credit_score", "feature_4", "feature_5"]
    )
    df["education"] = pd.Series(["bachelor", "master", "phd"] * 334)[:1000]
    df["employment_type"] = (
        pd.Series(["full_time", "part_time"] * 500)[:1000]
    )
    df["target"] = y

    logger.info(f"Datos cargados: {df.shape}")

    # Feature Engineering
    fe = FeatureEngineer(
        numerical_cols=["age", "income", "credit_score"],
        categorical_cols=["education", "employment_type"]
    )
    df_transformed = fe.fit_transform(df.drop(columns=["target"]))
    df_transformed["target"] = y

    # Split
    X_final = df_transformed.drop(columns=["target"])
    y_final = df_transformed["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y_final, test_size=0.2, random_state=42
    )

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # Train with MLflow
    model = train_model(
        X_train, y_train,
        {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1}
    )

    # Save model locally
    joblib.dump(model, "model/model.pkl")
    logger.info("Modelo guardado en model/model.pkl")
    logger.info("Pipeline completado!")

if __name__ == "__main__":
    run_pipeline()
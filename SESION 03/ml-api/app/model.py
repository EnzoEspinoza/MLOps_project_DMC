import joblib
import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

class ModelService:
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.version = "1.0.0"
        self.model_path = Path("model/model.pkl")
        self.features_path = Path("model/feature_names.pkl")

    def load(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modelo no encontrado en {self.model_path}"
            )
        self.model = joblib.load(self.model_path)
        self.feature_names = joblib.load(self.features_path)
        logger.info(
            f"Modelo v{self.version} cargado desde {self.model_path}"
        )

    def predict(self, features: dict) -> tuple:
        df = pd.DataFrame([features])
        df = pd.get_dummies(df).reindex(
            columns=self.feature_names, fill_value=0
        )
        prediction = int(self.model.predict(df)[0])
        probability = float(
            self.model.predict_proba(df)[0][1]
        )
        return prediction, probability

# Instancia singleton del servicio
model_service = ModelService()
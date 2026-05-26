import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Pipeline de feature engineering."""

    def __init__(self, numerical_cols: List[str], categorical_cols: List[str]):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self.scaler = StandardScaler()
        self.encoders: Dict[str, LabelEncoder] = {}
        self._is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ajusta y transforma los features."""
        logger.info("Iniciando feature engineering (fit_transform)")
        df = df.copy()

        # Escalar numericas
        df[self.numerical_cols] = self.scaler.fit_transform(
            df[self.numerical_cols]
        )

        # Encodear categoricas
        for col in self.categorical_cols:
            self.encoders[col] = LabelEncoder()
            df[col] = self.encoders[col].fit_transform(
                df[col].astype(str)
            )

        self._is_fitted = True
        logger.info(
            f"Features transformados: {len(self.numerical_cols)} num, "
            f"{len(self.categorical_cols)} cat"
        )
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforma features usando ajustes previos."""
        if not self._is_fitted:
            raise RuntimeError(
                "FeatureEngineer no ha sido ajustado. "
                "Llama fit_transform() primero."
            )
        df = df.copy()
        df[self.numerical_cols] = self.scaler.transform(
            df[self.numerical_cols]
        )
        for col in self.categorical_cols:
            df[col] = self.encoders[col].transform(
                df[col].astype(str)
            )
        return df
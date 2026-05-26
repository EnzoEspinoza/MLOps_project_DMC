import pandas as pd
import numpy as np
from src.features.engineering import FeatureEngineer

# Crear datos de prueba
np.random.seed(42)
df = pd.DataFrame({
    "age": np.random.randint(18, 70, 10),
    "income": np.random.uniform(20000, 150000, 10),
    "education": ["bachelor", "master"] * 5,
})

# Crear feature engineer
fe = FeatureEngineer(
    numerical_cols=["age", "income"],
    categorical_cols=["education"]
)

# Agregar breakpoint aquí →
result = fe.fit_transform(df)
print(result)
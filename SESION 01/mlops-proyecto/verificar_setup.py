import sklearn
import pandas as pd
import numpy as np
import mlflow
import fastapi
import pytest

print(f"scikit-learn: {sklearn.__version__}")
print(f"pandas: {pd.__version__}")
print(f"numpy: {np.__version__}")
print(f"mlflow: {mlflow.__version__}")
print(f"fastapi: {fastapi.__version__}")
print("Todas las librerias instaladas correctamente!")New-Item .gitignore
import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

def load_data(
    path: Union[str, Path],
    format: str = "csv",
    sample_frac: Optional[float] = None,
) -> pd.DataFrame:
    """Carga datos desde la ruta especificada.

    Args:
        path: Ruta al archivo de datos.
        format: Formato del archivo ('csv', 'parquet').
        sample_frac: Fraccion de datos a muestrear (0.0 a 1.0).

    Returns:
        DataFrame con los datos cargados.

    Raises:
        FileNotFoundError: Si la ruta no existe.
        ValueError: Si el formato no es soportado.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {path}")

    logger.info(f"Cargando datos desde {path} (formato: {format})")

    if format == "csv":
        df = pd.read_csv(path)
    elif format == "parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Formato no soportado: {format}. Use 'csv' o 'parquet'.")

    if sample_frac is not None:
        df = df.sample(frac=sample_frac, random_state=42)
        logger.info(f"Muestreo aplicado: {sample_frac*100}% de los datos")

    logger.info(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    return df
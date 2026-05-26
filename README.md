# MLOps Immersion & ML Engineering

Repositorio de trabajo para el Diplomado de IA Generativa y Ciencia de Datos, con foco en MLOps, ML Engineering y despliegue de modelos.

## Repositorio remoto

Este proyecto está vinculado al repositorio remoto:

https://github.com/EnzoEspinoza/MLOps_Immersion_-_ML_Engineering.git

## Visión general

La carpeta raíz contiene los ejercicios y proyectos de varias sesiones del curso:

- `SESION 01/`
  - Proyecto inicial de MLOps con `mlops-proyecto/`.
  - Contiene un servicio `FastAPI`, configuración de Docker, MLflow y pruebas básicas.
- `SESION 02/`
  - `mlops-proyecto/` evolucionado hacia un paquete Python con `pyproject.toml`, `setup.cfg`, pruebas unitarias y datos.
- `SESION 03/`
  - `ml-api/`: API para servicio de modelo de crédito con FastAPI y ejemplos de Postman.
- `SESION 04/`
  - Contiene experimentos con MLflow, comparación de modelos, registro y artefactos.
- `SESION 05/`
  - Material y talleres adicionales, incluyendo Docker, Postman y aplicaciones prácticas.

## Estructura del workspace

- `app/`, `src/`: código de la aplicación y módulos de modelo.
- `configs/`: archivos de configuración YAML.
- `data/`: datos crudos y conjuntos de entrenamiento.
- `model/`: modelos guardados y artefactos serializados.
- `tests/`: pruebas unitarias y de integración.
- `experiments/`: scripts de MLflow y pruebas de experimentación.

## Cómo usar este repositorio

1. Abre la sesión que deseas explorar, por ejemplo `SESION 03/ml-api/`.
2. Activa el entorno virtual local de la sesión si está disponible.
3. Instala dependencias con:
   - `pip install -r requirements.txt` o
   - `pip install -e .` en proyectos con `pyproject.toml`.
4. Ejecuta el proyecto según la sesión:
   - APIs con `uvicorn` o `python main.py`.
   - Experimentos con `python experiments/01_baseline.py`.
   - Pruebas con `pytest`.

## Objetivos de aprendizaje

- Diseño y puesta en marcha de pipelines de ML.
- Entrenamiento, evaluación y comparación de modelos.
- Registro de experimentos con MLflow.
- Despliegue de modelos con FastAPI.
- Uso de Docker y Postman para integración y testing.

import time, logging, uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from app.schemas import (
    PredictRequest, PredictResponse, HealthResponse, ErrorResponse
)
from app.model import model_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# Lifespan: ejecutar código en startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Cargando modelo...")
    model_service.load()
    logger.info("Modelo cargado!")
    yield
    # Shutdown
    logger.info("Apagando API")

# Crear aplicación FastAPI
app = FastAPI(
    title="ML Credit Risk API",
    description="API local para predicción de riesgo crediticio",
    version="1.0.0",
    lifespan=lifespan
)

# GET /health
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        model_loaded=model_service.model is not None,
        model_version=model_service.version
    )

# POST /v1/predict
@app.post("/v1/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    request_id = str(uuid.uuid4())
    start = time.time()
    try:
        features = request.model_dump()
        prediction, probability = model_service.predict(features)
        latency = (time.time() - start) * 1000

        logger.info(
            f"request_id={request_id} | pred={prediction} | "
            f"prob={probability:.4f} | latency={latency:.1f}ms"
        )

        return PredictResponse(
            request_id=request_id,
            prediction=prediction,
            probability=round(probability, 4),
            model_version=model_service.version
        )
    except Exception as e:
        logger.error(f"request_id={request_id} | error={str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Error handler personalizado
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=f"HTTP {exc.status_code}",
            detail=exc.detail
        ).model_dump()
    )
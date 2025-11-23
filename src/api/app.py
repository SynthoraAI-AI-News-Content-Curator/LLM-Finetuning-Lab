"""
Production-ready FastAPI application for model serving.
"""

import time
import logging
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

try:
    from prometheus_fastapi_instrumentator import Instrumentator
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

from src.core.config_manager import config
from src.utils.structured_logging import setup_production_logging
from src.core.error_handling import error_handler, ErrorSeverity

logger = setup_production_logging("api", level=config.monitoring.log_level)

# Rate limiting
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)


# Request/Response Models
class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: float


class SummarizationRequest(BaseModel):
    """Summarization request."""
    text: str = Field(..., min_length=10, max_length=10000)
    max_length: int = Field(200, ge=50, le=500)
    min_length: int = Field(50, ge=10, le=200)
    temperature: float = Field(0.7, ge=0.1, le=2.0)


class SummarizationResponse(BaseModel):
    """Summarization response."""
    summary: str
    model: str
    processing_time: float
    input_length: int
    output_length: int


class ClassificationRequest(BaseModel):
    """Classification request."""
    text: str = Field(..., min_length=10, max_length=5000)
    return_scores: bool = False


class ClassificationResponse(BaseModel):
    """Classification response."""
    label: str
    score: float
    all_scores: Optional[Dict[str, float]] = None
    processing_time: float


class BatchRequest(BaseModel):
    """Batch processing request."""
    texts: List[str] = Field(..., min_items=1, max_items=100)
    task: str = Field(..., pattern="^(summarization|classification)$")


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    timestamp: float


# Model management
class ModelManager:
    """Manage loaded models."""

    def __init__(self):
        """Initialize model manager."""
        self.models = {}
        self.tokenizers = {}

    async def load_model(self, model_name: str, task: str):
        """Load a model."""
        if model_name in self.models:
            return

        logger.info(f"Loading model: {model_name} for task: {task}")

        from src.training.fine_tuner import FineTuner

        try:
            tuner = FineTuner.load(model_name, task=task)
            self.models[model_name] = tuner.model
            self.tokenizers[model_name] = tuner.tokenizer

            logger.info(f"Model loaded successfully: {model_name}")

        except Exception as e:
            error_handler.handle_error(
                e,
                context={"model_name": model_name, "task": task},
                severity=ErrorSeverity.HIGH
            )
            raise

    def get_model(self, model_name: str):
        """Get loaded model."""
        if model_name not in self.models:
            raise ValueError(f"Model not loaded: {model_name}")
        return self.models[model_name]

    def get_tokenizer(self, model_name: str):
        """Get loaded tokenizer."""
        if model_name not in self.tokenizers:
            raise ValueError(f"Tokenizer not loaded: {model_name}")
        return self.tokenizers[model_name]


model_manager = ModelManager()


# Security
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    """Verify API key."""
    if not config.api.enable_auth:
        return True

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key missing"
        )

    if api_key != config.security.api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key"
        )

    return True


# Lifecycle management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logger.info("Starting API server...")

    # Load default model
    default_model = config.model.name
    try:
        await model_manager.load_model(default_model, "summarization")
    except Exception as e:
        logger.error(f"Failed to load default model: {e}")

    yield

    # Shutdown
    logger.info("Shutting down API server...")


# Create app
app = FastAPI(
    title="LLM Fine-Tuning Lab API",
    description="Production API for LLM inference",
    version="1.0.0",
    lifespan=lifespan,
)

# Middlewares
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.security.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Prometheus metrics
if PROMETHEUS_AVAILABLE and config.monitoring.enable_prometheus:
    Instrumentator().instrument(app).expose(app)


# Routes
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "LLM Fine-Tuning Lab API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=time.time()
    )


@app.get("/ready")
async def readiness_check():
    """Readiness check endpoint."""
    # Check if models are loaded
    if not model_manager.models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded"
        )

    return {"status": "ready"}


@app.post("/summarize", response_model=SummarizationResponse)
@limiter.limit(f"{config.api.rate_limit_per_minute}/minute")
async def summarize(
    request: SummarizationRequest,
    authenticated: bool = Depends(verify_api_key),
):
    """Generate summary for input text."""
    start_time = time.time()

    try:
        model = model_manager.get_model(config.model.name)
        tokenizer = model_manager.get_tokenizer(config.model.name)

        # Tokenize input
        inputs = tokenizer(
            request.text,
            max_length=config.data.max_source_length,
            truncation=True,
            return_tensors="pt"
        )

        # Generate summary
        outputs = model.generate(
            **inputs,
            max_length=request.max_length,
            min_length=request.min_length,
            temperature=request.temperature,
            do_sample=True,
        )

        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

        processing_time = time.time() - start_time

        return SummarizationResponse(
            summary=summary,
            model=config.model.name,
            processing_time=processing_time,
            input_length=len(request.text),
            output_length=len(summary),
        )

    except Exception as e:
        error_handler.handle_error(
            e,
            context={"endpoint": "summarize"},
            severity=ErrorSeverity.MEDIUM
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/classify", response_model=ClassificationResponse)
@limiter.limit(f"{config.api.rate_limit_per_minute}/minute")
async def classify(
    request: ClassificationRequest,
    authenticated: bool = Depends(verify_api_key),
):
    """Classify input text."""
    start_time = time.time()

    try:
        model = model_manager.get_model(config.model.name)
        tokenizer = model_manager.get_tokenizer(config.model.name)

        # Tokenize and classify
        inputs = tokenizer(request.text, return_tensors="pt", truncation=True)
        outputs = model(**inputs)

        # Get predictions
        import torch
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][predicted_class].item()

        processing_time = time.time() - start_time

        return ClassificationResponse(
            label=str(predicted_class),
            score=confidence,
            processing_time=processing_time,
        )

    except Exception as e:
        error_handler.handle_error(
            e,
            context={"endpoint": "classify"},
            severity=ErrorSeverity.MEDIUM
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/metrics")
async def get_metrics():
    """Get application metrics."""
    return {
        "models_loaded": len(model_manager.models),
        "error_stats": error_handler.get_error_stats(),
    }


if __name__ == "__main__":
    uvicorn.run(
        "src.api.app:app",
        host=config.api.host,
        port=config.api.port,
        workers=config.api.workers,
        reload=config.environment.value == "development",
    )

"""
FastAPI application for text classification using DistilBERT.
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ErrorResponse
)
from api.model_loader import get_model_loader, initialize_model_loader
from api.predictor import get_predictor


# Lifespan context manager for model loading
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - load model on startup."""
    # Load model on startup
    print("Loading model on startup...")
    try:
        model_loader = get_model_loader()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    
    yield
    
    # Cleanup on shutdown
    print("Shutting down application...")


# Create FastAPI app
app = FastAPI(
    title="Topic Classification API",
    description="API for classifying news articles into topics (World, Sports, Business, Sci/Tech) using DistilBERT",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Topic Classification API",
        "version": "1.0.0",
        "model": "DistilBERT",
        "classes": ["World", "Sports", "Business", "Sci/Tech"],
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict_batch",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    try:
        model_loader = get_model_loader()
        return HealthResponse(
            status="healthy",
            model_loaded=model_loader.is_loaded(),
            device=model_loader.get_device()
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unavailable: {str(e)}"
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Classify a single news article into a topic.
    
    - **text**: The news article text to classify (1-10000 characters)
    
    Returns the predicted topic class with confidence score and probabilities for all classes.
    """
    try:
        predictor = get_predictor()
        result = predictor.predict_single(request.text)
        
        return PredictionResponse(
            predicted_class=result['predicted_class'],
            confidence=result['confidence'],
            class_probabilities=result['class_probabilities'],
            demo_mode=result.get('demo_mode', False)
        )
    
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not available: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/predict_batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Classify multiple news articles into topics.
    
    - **texts**: List of news article texts to classify (1-100 texts)
    
    Returns predictions for all texts with confidence scores and class probabilities.
    """
    try:
        predictor = get_predictor()
        results = predictor.predict_batch(request.texts)
        
        predictions = []
        for result in results:
            if 'error' in result:
                # Handle prediction errors
                predictions.append(PredictionResponse(
                    predicted_class="Error",
                    confidence=0.0,
                    class_probabilities={}
                ))
            else:
                predictions.append(PredictionResponse(
                    predicted_class=result['predicted_class'],
                    confidence=result['confidence'],
                    class_probabilities=result['class_probabilities'],
                    demo_mode=result.get('demo_mode', False)
                ))
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_processed=len(predictions)
        )
    
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not available: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction error: {str(e)}"
        )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get information about the loaded model."""
    try:
        model_loader = get_model_loader()
        predictor = get_predictor()
        
        return {
            "model_name": "DistilBERT",
            "model_variant": "distilbert-base-uncased",
            "num_classes": 4,
            "classes": model_loader.get_label_mapping(),
            "device": model_loader.get_device(),
            "model_loaded": model_loader.is_loaded(),
            "tokenizer_loaded": model_loader.tokenizer is not None
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error getting model info: {str(e)}"
        )


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=str(exc)
        ).model_dump()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc)
        ).model_dump()
    )


if __name__ == "__main__":
    import uvicorn
    
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

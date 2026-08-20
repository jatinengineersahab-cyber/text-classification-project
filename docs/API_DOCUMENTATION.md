# API Documentation

## Topic Classification API

This API classifies news articles into 4 topics: World, Sports, Business, and Sci/Tech using a DistilBERT model.

## Base URL

- **Local**: `http://localhost:8000`
- **Hugging Face Spaces**: `https://your-space-name.hf.space`

## Authentication

Currently, no authentication is required.

## Endpoints

### 1. Root Endpoint

**GET /**

Returns basic information about the API.

**Response:**
```json
{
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
```

### 2. Health Check

**GET /health**

Check if the API is running and the model is loaded.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu"
}
```

### 3. Single Prediction

**POST /predict**

Classify a single news article.

**Request Body:**
```json
{
  "text": "The basketball team won the championship game last night."
}
```

**Parameters:**
- `text` (string, required): News article text (1-10000 characters)

**Response:**
```json
{
  "predicted_class": "Sports",
  "confidence": 0.95,
  "class_probabilities": {
    "World": 0.02,
    "Sports": 0.95,
    "Business": 0.02,
    "Sci/Tech": 0.01
  },
  "demo_mode": false
}
```

**Example using curl:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "The basketball team won the championship game."}'
```

### 4. Batch Prediction

**POST /predict_batch**

Classify multiple news articles at once.

**Request Body:**
```json
{
  "texts": [
    "The president announced new trade agreements.",
    "The basketball team won the championship game.",
    "Stock markets reached record highs today."
  ]
}
```

**Parameters:**
- `texts` (array, required): List of news article texts (1-100 texts)

**Response:**
```json
{
  "predictions": [
    {
      "predicted_class": "World",
      "confidence": 0.92,
      "class_probabilities": {
        "World": 0.92,
        "Sports": 0.03,
        "Business": 0.04,
        "Sci/Tech": 0.01
      },
      "demo_mode": false
    },
    {
      "predicted_class": "Sports",
      "confidence": 0.95,
      "class_probabilities": {
        "World": 0.02,
        "Sports": 0.95,
        "Business": 0.02,
        "Sci/Tech": 0.01
      },
      "demo_mode": false
    }
  ],
  "total_processed": 2
}
```

**Example using curl:**
```bash
curl -X POST "http://localhost:8000/predict_batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "The president announced new trade agreements.",
      "The basketball team won the championship game."
    ]
  }'
```

### 5. Model Information

**GET /model/info**

Get information about the loaded model.

**Response:**
```json
{
  "model_name": "DistilBERT",
  "model_variant": "distilbert-base-uncased",
  "num_classes": 4,
  "classes": {
    "0": "World",
    "1": "Sports",
    "2": "Business",
    "3": "Sci/Tech"
  },
  "device": "cpu",
  "model_loaded": true,
  "tokenizer_loaded": true
}
```

## Error Responses

The API uses standard HTTP status codes and returns error details in the response body.

**Example Error Response:**
```json
{
  "error": "Validation error",
  "detail": "Text cannot be empty"
}
```

**Common Status Codes:**
- `200 OK`: Request successful
- `422 Unprocessable Entity`: Validation error
- `500 Internal Server Error`: Server error
- `503 Service Unavailable`: Model not loaded

## Interactive Documentation

The API includes interactive Swagger documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Rate Limiting

Currently, no rate limiting is implemented. Consider adding rate limiting for production use.

## Performance

- **Average response time**: ~50-100ms per prediction
- **Batch processing**: ~30-50ms per text in batch
- **Maximum batch size**: 100 texts

## Demo Mode

If the trained model is not available, the API will fall back to demo mode, which uses simple keyword-based classification. Demo mode predictions will have `"demo_mode": true` in the response.

## Python Client Example

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "The basketball team won the game."}
)
result = response.json()
print(f"Predicted: {result['predicted_class']} with confidence {result['confidence']:.2f}")

# Batch prediction
response = requests.post(
    "http://localhost:8000/predict_batch",
    json={
        "texts": [
            "The president announced new policies.",
            "The team won the championship."
        ]
    }
)
results = response.json()
for prediction in results['predictions']:
    print(f"{prediction['predicted_class']}: {prediction['confidence']:.2f}")
```

## JavaScript Client Example

```javascript
// Single prediction
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    text: 'The basketball team won the game.'
  })
})
.then(response => response.json())
.then(data => console.log(data));

// Batch prediction
fetch('http://localhost:8000/predict_batch', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    texts: [
      'The president announced new policies.',
      'The team won the championship.'
    ]
  })
})
.then(response => response.json())
.then(data => console.log(data));
```

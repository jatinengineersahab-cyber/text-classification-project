# Topic Classification API with DistilBERT

A complete end-to-end Deep Learning project for news topic classification using DistilBERT. This project demonstrates the full ML pipeline from data collection to deployment.

## Project Overview

This project classifies news articles into 4 categories:
- **World** - World news and international affairs
- **Sports** - Sports news and updates
- **Business** - Business and financial news
- **Sci/Tech** - Science and technology news

## Tech Stack

- **Deep Learning**: Hugging Face Transformers (DistilBERT), PyTorch
- **API**: FastAPI
- **Deployment**: Hugging Face Spaces (Docker)
- **Data**: AG News dataset (127K news articles)

## Hardware Requirements

- **Minimum**: 8GB RAM, modern CPU (i5/Ryzen 5 or better)
- **Recommended**: 16GB RAM or entry-level GPU (GTX 1650, RTX 3050)
- **Training time**: 45-90 minutes on CPU, 5-10 minutes on GPU

## Project Structure

```
text-classification-project/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned and tokenized data
├── models/                    # Trained model checkpoints
├── notebooks/                 # Jupyter notebooks for exploration
├── src/
│   ├── api/                   # FastAPI application
│   ├── models/                # Model definitions
│   ├── preprocessing/         # Data cleaning functions
│   └── utils/                 # Helper functions
├── tests/                     # Unit tests
├── results/                   # Evaluation results
├── examples/                  # Usage examples
├── docs/                      # Documentation
├── Dockerfile                 # Container configuration
├── requirements.txt          # Python dependencies
└── README.md                  # This file
```

## Setup Instructions

### 1. Clone the repository
```bash
git clone <repository-url>
cd text-classification-project
```

### 2. Create virtual environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## Usage

### Data Processing
Run the notebooks in order:
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/02_data_cleaning.ipynb
jupyter notebook notebooks/03_feature_engineering.ipynb
```

### Model Training
```bash
jupyter notebook notebooks/04_model_training.ipynb
```

### Model Evaluation
```bash
jupyter notebook notebooks/05_model_evaluation.ipynb
```

### API Development
Run the FastAPI server:
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Access the API documentation at: `http://localhost:8000/docs`

### Docker Deployment
Build and run the Docker container:
```bash
docker build -t text-classification-api .
docker run -p 8000:8000 text-classification-api
```

### Testing
Run the test suite:
```bash
pytest tests/
```

## API Endpoints

### POST /predict
Classify a single news article:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your news article text here"}'
```

### POST /predict_batch
Classify multiple news articles:
```bash
curl -X POST "http://localhost:8000/predict_batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Article 1", "Article 2", "Article 3"]}'
```

### GET /health
Health check endpoint:
```bash
curl http://localhost:8000/health
```

## Model Performance

The trained model achieves approximately:
- **Accuracy**: 92-94% on test set
- **Training time**: 45-90 minutes (CPU) or 5-10 minutes (GPU)
- **Inference time**: <50ms per request

## Deployment

### Hugging Face Spaces
1. Create a Hugging Face account at https://huggingface.co
2. Create a new Space with Docker template
3. Upload the project files (excluding notebooks, tests, examples)
4. The Space will auto-deploy
5. Access your API at the provided URL

**Files to upload to Hugging Face Spaces:**
- `app.py` (entry point)
- `src/` (source code)
- `models/` (trained model and tokenizer)
- `requirements.txt`
- `Dockerfile`
- `README.md`

**Important:** If you don't have a trained model yet, the API will automatically fall back to demo mode, which uses simple keyword-based classification. To use the full trained model, complete the model training notebooks first.

### Local Docker Deployment
```bash
# Build the Docker image
docker build -t text-classification-api .

# Run the container
docker run -p 8000:8000 text-classification-api

# Or use docker-compose
docker-compose up --build
```

### Docker Compose
```bash
# Start the service
docker-compose up

# Build and start
docker-compose up --build

# Stop the service
docker-compose down
```

### Local Development
```bash
# Start the API locally
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Access the API documentation
# Open http://localhost:8000/docs in your browser
```

See `docs/API_DOCUMENTATION.md` for detailed API documentation and usage examples.

## Learning Outcomes

This project teaches:
- **Data Cleaning**: Text preprocessing, handling missing values
- **Feature Engineering**: Tokenization, embeddings, attention mechanisms
- **Deep Learning**: Transformer models, fine-tuning, transfer learning
- **API Development**: FastAPI, RESTful services, input validation
- **Deployment**: Docker, containerization, cloud deployment
- **MLOps**: Model versioning, testing, monitoring

## Contributing

This is an educational project. Feel free to fork and modify for learning purposes.

## License

MIT License - feel free to use this project for educational purposes.

## Acknowledgments

- AG News dataset from Hugging Face
- DistilBERT model from Hugging Face Transformers
- FastAPI framework

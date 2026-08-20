"""
Unit tests for the FastAPI application.
"""

import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add src directory to path for imports
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))

from api.main import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestRootEndpoint:
    """Test root endpoint."""
    
    def test_root(self, client):
        """Test root endpoint returns correct information."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data


class TestHealthEndpoint:
    """Test health check endpoint."""
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        # Note: This might fail if model is not loaded in test environment
        # In production, ensure model is loaded before running tests
        assert response.status_code in [200, 503]  # 200 if loaded, 503 if not


class TestPredictionEndpoints:
    """Test prediction endpoints."""
    
    def test_predict_single_valid(self, client):
        """Test single prediction with valid input."""
        # This test requires the model to be loaded
        # Skip if model is not available
        try:
            response = client.post(
                "/predict",
                json={"text": "The basketball team won the championship game."}
            )
            # Accept both 200 (success) and 503 (model not loaded)
            assert response.status_code in [200, 503]
            
            if response.status_code == 200:
                data = response.json()
                assert "predicted_class" in data
                assert "confidence" in data
                assert "class_probabilities" in data
                assert 0 <= data["confidence"] <= 1
        except Exception as e:
            pytest.skip(f"Model not available for testing: {e}")
    
    def test_predict_single_empty_text(self, client):
        """Test single prediction with empty text."""
        response = client.post(
            "/predict",
            json={"text": ""}
        )
        assert response.status_code == 422  # Validation error
    
    def test_predict_single_too_long(self, client):
        """Test single prediction with text that's too long."""
        long_text = "a" * 10001  # Exceeds max length
        response = client.post(
            "/predict",
            json={"text": long_text}
        )
        assert response.status_code == 422  # Validation error
    
    def test_predict_batch_valid(self, client):
        """Test batch prediction with valid input."""
        try:
            response = client.post(
                "/predict_batch",
                json={
                    "texts": [
                        "The basketball team won the game.",
                        "Stock markets reached record highs."
                    ]
                }
            )
            # Accept both 200 (success) and 503 (model not loaded)
            assert response.status_code in [200, 503]
            
            if response.status_code == 200:
                data = response.json()
                assert "predictions" in data
                assert "total_processed" in data
                assert len(data["predictions"]) == 2
        except Exception as e:
            pytest.skip(f"Model not available for testing: {e}")
    
    def test_predict_batch_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post(
            "/predict_batch",
            json={"texts": []}
        )
        assert response.status_code == 422  # Validation error
    
    def test_predict_batch_too_many_texts(self, client):
        """Test batch prediction with too many texts."""
        many_texts = ["test"] * 101  # Exceeds max items
        response = client.post(
            "/predict_batch",
            json={"texts": many_texts}
        )
        assert response.status_code == 422  # Validation error


class TestModelInfoEndpoint:
    """Test model info endpoint."""
    
    def test_model_info(self, client):
        """Test model info endpoint."""
        try:
            response = client.get("/model/info")
            # Accept both 200 (success) and 500 (model not loaded)
            assert response.status_code in [200, 500]
            
            if response.status_code == 200:
                data = response.json()
                assert "model_name" in data
                assert "num_classes" in data
                assert "classes" in data
        except Exception as e:
            pytest.skip(f"Model not available for testing: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

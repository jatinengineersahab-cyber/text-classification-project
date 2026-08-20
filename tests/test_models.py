"""
Unit tests for model functions.
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src directory to path for imports
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))

from models.distilbert_classifier import DistilBertClassifier, create_model, count_parameters


class TestDistilBertClassifier:
    """Test DistilBERT classifier."""
    
    @pytest.fixture
    def model(self):
        """Create a model instance for testing."""
        return create_model(num_labels=4, dropout=0.3, pretrained=True)
    
    def test_model_creation(self, model):
        """Test model creation."""
        assert model is not None
        assert model.num_labels == 4
    
    def test_model_forward_pass(self, model):
        """Test model forward pass."""
        # Create dummy input
        batch_size = 2
        seq_length = 128
        input_ids = torch.randint(0, 30522, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)
        labels = torch.randint(0, 4, (batch_size,))
        
        # Forward pass
        outputs = model(input_ids, attention_mask, labels)
        
        assert 'loss' in outputs
        assert 'logits' in outputs
        assert outputs['logits'].shape == (batch_size, 4)
    
    def test_model_forward_without_labels(self, model):
        """Test model forward pass without labels."""
        batch_size = 2
        seq_length = 128
        input_ids = torch.randint(0, 30522, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)
        
        # Forward pass without labels
        outputs = model(input_ids, attention_mask)
        
        assert 'loss' in outputs
        assert outputs['loss'] is None
        assert 'logits' in outputs
    
    def test_model_prediction(self, model):
        """Test model prediction method."""
        batch_size = 2
        seq_length = 128
        input_ids = torch.randint(0, 30522, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)
        
        # Make predictions
        predictions = model.predict(input_ids, attention_mask)
        
        assert predictions.shape == (batch_size,)
        assert all(0 <= pred < 4 for pred in predictions.numpy())
    
    def test_count_parameters(self, model):
        """Test parameter counting."""
        param_count = count_parameters(model)
        assert param_count > 0
        assert isinstance(param_count, int)


class TestCreateModel:
    """Test model creation function."""
    
    def test_create_model_pretrained(self):
        """Test creating model with pretrained weights."""
        model = create_model(num_labels=4, pretrained=True)
        assert model is not None
        assert model.num_labels == 4
    
    def test_create_model_custom_config(self):
        """Test creating model with custom configuration."""
        model = create_model(num_labels=4, dropout=0.5, pretrained=True)
        assert model is not None
        assert model.num_labels == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

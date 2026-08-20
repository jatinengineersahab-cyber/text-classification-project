"""
Model loading utilities for the API.
"""

import torch
import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from models.distilbert_classifier import DistilBertClassifier, create_model
from preprocessing.tokenizer import DistilBertTokenizerWrapper


class ModelLoader:
    """Class to load and manage the trained model and tokenizer."""
    
    def __init__(
        self,
        model_path: str = None,
        tokenizer_path: str = None,
        device: str = None
    ):
        """
        Initialize the model loader.
        
        Args:
            model_path: Path to the trained model checkpoint
            tokenizer_path: Path to the tokenizer
            device: Device to load model on ('cuda' or 'cpu')
        """
        # Set default paths relative to this file
        if model_path is None:
            model_path = str(Path(__file__).parent.parent.parent / 'models' / 'model_for_deployment.pt')
        if tokenizer_path is None:
            tokenizer_path = str(Path(__file__).parent.parent.parent / 'models' / 'tokenizer')
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.model = None
        self.tokenizer = None
        self.label_mapping = {
            0: 'World',
            1: 'Sports',
            2: 'Business',
            3: 'Sci/Tech'
        }
        
        print(f"ModelLoader initialized with device: {self.device}")
    
    def load_model(self) -> None:
        """Load the trained model."""
        try:
            # Check if model file exists
            if not Path(self.model_path).exists():
                print(f"Model file not found at {self.model_path}")
                print("Creating a new untrained model for demonstration...")
                # Create untrained model for demonstration
                self.model = create_model(
                    num_labels=4,
                    dropout=0.3,
                    model_name='distilbert-base-uncased',
                    pretrained=True
                )
                self.model = self.model.to(self.device)
                self.model.eval()
                print("Untrained model created (for demonstration only)")
                return
            
            print(f"Loading model from {self.model_path}...")
            
            # Load checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Get model configuration
            model_config = checkpoint.get('model_config', {})
            num_labels = model_config.get('num_labels', 4)
            dropout = model_config.get('dropout', 0.3)
            model_name = model_config.get('model_name', 'distilbert-base-uncased')
            
            # Create model
            self.model = create_model(
                num_labels=num_labels,
                dropout=dropout,
                model_name=model_name,
                pretrained=True
            )
            
            # Load state dict
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"Model loaded successfully on {self.device}")
            print(f"Model accuracy from checkpoint: {checkpoint.get('test_accuracy', 'N/A')}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def load_tokenizer(self) -> None:
        """Load the tokenizer."""
        try:
            # Check if tokenizer directory exists
            if not Path(self.tokenizer_path).exists():
                print(f"Tokenizer not found at {self.tokenizer_path}")
                print("Creating new tokenizer from pretrained model...")
                # Create new tokenizer from pretrained model
                self.tokenizer = DistilBertTokenizerWrapper(model_name='distilbert-base-uncased')
                print("New tokenizer created (for demonstration only)")
                return
            
            print(f"Loading tokenizer from {self.tokenizer_path}...")
            self.tokenizer = DistilBertTokenizerWrapper.load_tokenizer(self.tokenizer_path)
            print("Tokenizer loaded successfully")
        except Exception as e:
            print(f"Error loading tokenizer: {e}")
            # Fallback to creating new tokenizer
            print("Creating fallback tokenizer from pretrained model...")
            self.tokenizer = DistilBertTokenizerWrapper(model_name='distilbert-base-uncased')
            print("Fallback tokenizer created")
    
    def load_all(self) -> None:
        """Load both model and tokenizer."""
        self.load_tokenizer()
        self.load_model()
        print("Model and tokenizer loaded successfully!")
    
    def is_loaded(self) -> bool:
        """Check if model and tokenizer are loaded."""
        return self.model is not None and self.tokenizer is not None
    
    def get_device(self) -> str:
        """Get the device the model is loaded on."""
        return self.device
    
    def get_label_mapping(self) -> dict:
        """Get the label mapping."""
        return self.label_mapping


# Global model loader instance
_model_loader = None


def get_model_loader() -> ModelLoader:
    """
    Get the global model loader instance.
    
    Returns:
        ModelLoader instance
    """
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
        _model_loader.load_all()
    return _model_loader


def initialize_model_loader(
    model_path: str = None,
    tokenizer_path: str = None,
    device: str = None
) -> ModelLoader:
    """
    Initialize the global model loader with custom paths.
    
    Args:
        model_path: Path to the trained model checkpoint
        tokenizer_path: Path to the tokenizer
        device: Device to load model on
        
    Returns:
        ModelLoader instance
    """
    global _model_loader
    _model_loader = ModelLoader(model_path, tokenizer_path, device)
    _model_loader.load_all()
    return _model_loader

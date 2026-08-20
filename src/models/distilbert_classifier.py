"""
DistilBERT model for text classification.
"""

import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertConfig
from typing import Dict


class DistilBertClassifier(nn.Module):
    """DistilBERT model for multi-class text classification."""
    
    def __init__(
        self, 
        num_labels: int = 4,
        dropout: float = 0.3,
        model_name: str = 'distilbert-base-uncased'
    ):
        """
        Initialize the DistilBERT classifier.
        
        Args:
            num_labels: Number of classification labels
            dropout: Dropout rate for regularization
            model_name: Pre-trained model name
        """
        super(DistilBertClassifier, self).__init__()
        
        self.num_labels = num_labels
        self.model_name = model_name
        
        # Load pre-trained DistilBERT
        self.distilbert = DistilBertModel.from_pretrained(model_name)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Classification head
        self.classifier = nn.Linear(
            self.distilbert.config.hidden_size, 
            num_labels
        )
        
        print(f"Model initialized: {model_name}")
        print(f"Number of labels: {num_labels}")
        print(f"Dropout rate: {dropout}")
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Ground truth labels (optional)
            
        Returns:
            Dictionary with loss (if labels provided) and logits
        """
        # Get DistilBERT outputs
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use the [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout
        pooled_output = self.dropout(pooled_output)
        
        # Get logits
        logits = self.classifier(pooled_output)
        
        # Calculate loss if labels are provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return {
            'loss': loss,
            'logits': logits
        }
    
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Make predictions without calculating loss.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            
        Returns:
            Predicted class labels
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            predictions = torch.argmax(outputs['logits'], dim=-1)
        return predictions


def create_model(
    num_labels: int = 4,
    dropout: float = 0.3,
    model_name: str = 'distilbert-base-uncased',
    pretrained: bool = True
) -> DistilBertClassifier:
    """
    Create a DistilBERT classifier.
    
    Args:
        num_labels: Number of classification labels
        dropout: Dropout rate
        model_name: Pre-trained model name
        pretrained: Whether to use pre-trained weights
        
    Returns:
        DistilBertClassifier instance
    """
    if pretrained:
        model = DistilBertClassifier(num_labels, dropout, model_name)
    else:
        # Create model with random initialization
        config = DistilBertConfig.from_pretrained(model_name)
        model = DistilBertClassifier(num_labels, dropout, model_name)
        # Reinitialize with random weights
        model.distilbert = DistilBertModel(config)
    
    return model


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in the model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

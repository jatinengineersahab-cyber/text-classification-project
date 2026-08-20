"""
Tokenization functions for DistilBERT model.
"""

import torch
from transformers import DistilBertTokenizerFast
from typing import List, Dict, Tuple
import pandas as pd


class DistilBertTokenizerWrapper:
    """Wrapper class for DistilBERT tokenizer."""
    
    def __init__(self, model_name: str = 'distilbert-base-uncased'):
        """
        Initialize the tokenizer.
        
        Args:
            model_name: Name of the pre-trained model to use
        """
        self.model_name = model_name
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        print(f"Tokenizer loaded: {model_name}")
    
    def tokenize_single(self, text: str, max_length: int = 512) -> Dict[str, torch.Tensor]:
        """
        Tokenize a single text string.
        
        Args:
            text: Input text string
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with input_ids and attention_mask
        """
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        return encoding
    
    def tokenize_batch(self, texts: List[str], max_length: int = 512) -> Dict[str, torch.Tensor]:
        """
        Tokenize a batch of text strings.
        
        Args:
            texts: List of input text strings
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with input_ids and attention_mask
        """
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt'
        )
        return encodings
    
    def tokenize_dataset(
        self, 
        texts: List[str], 
        labels: List[int], 
        max_length: int = 512
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Tokenize a complete dataset with labels.
        
        Args:
            texts: List of input text strings
            labels: List of integer labels
            max_length: Maximum sequence length
            
        Returns:
            Tuple of (encodings, labels_tensor)
        """
        encodings = self.tokenize_batch(texts, max_length)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        return encodings, labels_tensor
    
    def decode(self, input_ids: torch.Tensor) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            input_ids: Tensor of token IDs
            
        Returns:
            Decoded text string
        """
        return self.tokenizer.decode(input_ids, skip_special_tokens=True)
    
    def save_tokenizer(self, save_path: str) -> None:
        """
        Save the tokenizer to disk.
        
        Args:
            save_path: Path to save the tokenizer
        """
        self.tokenizer.save_pretrained(save_path)
        print(f"Tokenizer saved to {save_path}")
    
    @classmethod
    def load_tokenizer(cls, load_path: str) -> 'DistilBertTokenizerWrapper':
        """
        Load a tokenizer from disk.
        
        Args:
            load_path: Path to load the tokenizer from
            
        Returns:
            DistilBertTokenizerWrapper instance
        """
        tokenizer = DistilBertTokenizerFast.from_pretrained(load_path)
        instance = cls.__new__(cls)
        instance.model_name = load_path
        instance.tokenizer = tokenizer
        print(f"Tokenizer loaded from {load_path}")
        return instance


class NewsDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for news classification."""
    
    def __init__(self, encodings: Dict[str, torch.Tensor], labels: torch.Tensor):
        """
        Initialize the dataset.
        
        Args:
            encodings: Dictionary with input_ids and attention_mask
            labels: Tensor of labels
        """
        self.encodings = encodings
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item


def create_data_loaders(
    train_dataset: NewsDataset,
    val_dataset: NewsDataset,
    batch_size: int = 16,
    num_workers: int = 0
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create PyTorch data loaders for training and validation.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        batch_size: Batch size for data loaders
        num_workers: Number of workers for data loading
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, val_loader


def prepare_data_from_csv(
    csv_path: str,
    tokenizer: DistilBertTokenizerWrapper,
    max_length: int = 512
) -> NewsDataset:
    """
    Prepare dataset from CSV file.
    
    Args:
        csv_path: Path to CSV file
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
        
    Returns:
        NewsDataset instance
    """
    df = pd.read_csv(csv_path)
    texts = df['text'].tolist()
    labels = df['label'].tolist()
    
    encodings, labels_tensor = tokenizer.tokenize_dataset(texts, labels, max_length)
    return NewsDataset(encodings, labels_tensor)

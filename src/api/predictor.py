"""
Prediction logic for the API.
"""

import torch
import numpy as np
from typing import Dict, List
from .model_loader import get_model_loader


class Predictor:
    """Class to handle predictions using the loaded model."""
    
    def __init__(self):
        """Initialize the predictor."""
        self.model_loader = get_model_loader()
        self.label_mapping = self.model_loader.get_label_mapping()
    
    def predict_single(self, text: str) -> Dict:
        """
        Make a prediction for a single text.
        
        Args:
            text: Input text to classify
            
        Returns:
            Dictionary with prediction results
        """
        if not self.model_loader.is_loaded():
            raise RuntimeError("Model not loaded. Call load_all() first.")
        
        # Try to use the trained model first
        try:
            # Tokenize input
            encoding = self.model_loader.tokenizer.tokenize_single(text, max_length=512)
            
            # Move to device
            input_ids = encoding['input_ids'].to(self.model_loader.device)
            attention_mask = encoding['attention_mask'].to(self.model_loader.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model_loader.model(input_ids, attention_mask)
                logits = outputs['logits']
                probabilities = torch.softmax(logits, dim=-1)
                predicted_class_idx = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class_idx].item()
            
            # Convert to label names
            predicted_class = self.label_mapping[predicted_class_idx]
            
            # Create class probabilities dictionary
            class_probabilities = {}
            for idx, label in self.label_mapping.items():
                class_probabilities[label] = probabilities[0][idx].item()
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'class_probabilities': class_probabilities
            }
        except Exception as e:
            print(f"Error using trained model, falling back to demo mode: {e}")
            return self.predict_demo(text)
    
    def predict_demo(self, text: str) -> Dict:
        """
        Make a demo prediction (simple keyword-based classification).
        This is used when the trained model is not available.
        
        Args:
            text: Input text to classify
            
        Returns:
            Dictionary with prediction results
        """
        text_lower = text.lower()
        
        # Simple keyword-based classification for demo
        scores = {
            'World': 0.0,
            'Sports': 0.0,
            'Business': 0.0,
            'Sci/Tech': 0.0
        }
        
        # World keywords
        world_keywords = ['president', 'government', 'country', 'nation', 'war', 'peace', 'international', 'foreign']
        for keyword in world_keywords:
            if keyword in text_lower:
                scores['World'] += 1
        
        # Sports keywords
        sports_keywords = ['game', 'team', 'player', 'score', 'win', 'championship', 'sport', 'basketball', 'football']
        for keyword in sports_keywords:
            if keyword in text_lower:
                scores['Sports'] += 1
        
        # Business keywords
        business_keywords = ['stock', 'market', 'economy', 'company', 'business', 'financial', 'trade', 'economic']
        for keyword in business_keywords:
            if keyword in text_lower:
                scores['Business'] += 1
        
        # Sci/Tech keywords
        tech_keywords = ['technology', 'science', 'research', 'computer', 'software', 'internet', 'digital', 'scientist']
        for keyword in tech_keywords:
            if keyword in text_lower:
                scores['Sci/Tech'] += 1
        
        # Normalize scores to probabilities
        total_score = sum(scores.values()) + 0.1  # Add small base to avoid division by zero
        class_probabilities = {k: (v + 0.025) / total_score for k, v in scores.items()}
        
        # Get predicted class
        predicted_class = max(class_probabilities, key=class_probabilities.get)
        confidence = class_probabilities[predicted_class]
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'class_probabilities': class_probabilities,
            'demo_mode': True
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Make predictions for multiple texts.
        
        Args:
            texts: List of input texts to classify
            
        Returns:
            List of prediction result dictionaries
        """
        if not self.model_loader.is_loaded():
            raise RuntimeError("Model not loaded. Call load_all() first.")
        
        predictions = []
        for text in texts:
            try:
                prediction = self.predict_single(text)
                predictions.append(prediction)
            except Exception as e:
                print(f"Error predicting text '{text[:50]}...': {e}")
                # Fall back to demo mode for this text
                try:
                    prediction = self.predict_demo(text)
                    predictions.append(prediction)
                except Exception as demo_error:
                    print(f"Demo mode also failed: {demo_error}")
                    predictions.append({
                        'predicted_class': 'Error',
                        'confidence': 0.0,
                        'class_probabilities': {},
                        'error': str(e)
                    })
        
        return predictions
    
    def predict_with_cleaning(self, text: str) -> Dict:
        """
        Make prediction with text cleaning.
        
        Args:
            text: Input text to classify
            
        Returns:
            Dictionary with prediction results
        """
        from ..preprocessing.text_cleaner import TextCleaner
        
        # Clean text
        cleaner = TextCleaner()
        cleaned_text = cleaner.clean_text(text)
        
        # Make prediction
        return self.predict_single(cleaned_text)


# Global predictor instance
_predictor = None


def get_predictor() -> Predictor:
    """
    Get the global predictor instance.
    
    Returns:
        Predictor instance
    """
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor

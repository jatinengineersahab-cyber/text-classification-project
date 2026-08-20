"""
Text cleaning functions for preprocessing news articles.
"""

import re
import string
from typing import List


class TextCleaner:
    """Class for cleaning and preprocessing text data."""
    
    def __init__(self):
        """Initialize the TextCleaner."""
        pass
    
    def clean_text(self, text: str) -> str:
        """
        Clean a single text string.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = self._remove_html_tags(text)
        
        # Remove URLs
        text = self._remove_urls(text)
        
        # Remove email addresses
        text = self._remove_emails(text)
        
        # Remove extra whitespace
        text = self._remove_extra_whitespace(text)
        
        # Remove special characters but keep basic punctuation
        text = self._remove_special_chars(text)
        
        return text.strip()
    
    def _remove_html_tags(self, text: str) -> str:
        """Remove HTML tags from text."""
        html_pattern = re.compile(r'<.*?>')
        return html_pattern.sub('', text)
    
    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        url_pattern = re.compile(r'http\S+|www\S+|https\S+')
        return url_pattern.sub('', text)
    
    def _remove_emails(self, text: str) -> str:
        """Remove email addresses from text."""
        email_pattern = re.compile(r'\S+@\S+')
        return email_pattern.sub('', text)
    
    def _remove_extra_whitespace(self, text: str) -> str:
        """Remove extra whitespace from text."""
        return re.sub(r'\s+', ' ', text)
    
    def _remove_special_chars(self, text: str) -> str:
        """
        Remove special characters but keep basic punctuation.
        Keep: letters, numbers, spaces, and basic punctuation (. , ! ?)
        """
        # Keep alphanumeric, spaces, and basic punctuation
        pattern = re.compile(r'[^a-zA-Z0-9\s.,!?]')
        return pattern.sub('', text)
    
    def clean_batch(self, texts: List[str]) -> List[str]:
        """
        Clean a batch of text strings.
        
        Args:
            texts: List of raw text strings
            
        Returns:
            List of cleaned text strings
        """
        return [self.clean_text(text) for text in texts]
    
    def remove_numbers(self, text: str) -> str:
        """Remove numbers from text."""
        return re.sub(r'\d+', '', text)
    
    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation from text."""
        return text.translate(str.maketrans('', '', string.punctuation))
    
    def truncate_text(self, text: str, max_length: int = 512) -> str:
        """
        Truncate text to maximum length (for BERT models).
        
        Args:
            text: Input text
            max_length: Maximum length in characters
            
        Returns:
            Truncated text
        """
        if len(text) <= max_length:
            return text
        return text[:max_length]


def basic_clean(text: str) -> str:
    """
    Basic text cleaning function.
    
    Args:
        text: Raw text string
        
    Returns:
            Cleaned text string
    """
    cleaner = TextCleaner()
    return cleaner.clean_text(text)

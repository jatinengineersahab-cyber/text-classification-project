"""
Unit tests for preprocessing functions.
"""

import pytest
import sys
from pathlib import Path

# Add src directory to path for imports
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))

from preprocessing.text_cleaner import TextCleaner, basic_clean


class TestTextCleaner:
    """Test text cleaning functionality."""
    
    @pytest.fixture
    def cleaner(self):
        """Create a TextCleaner instance."""
        return TextCleaner()
    
    def test_clean_text_basic(self, cleaner):
        """Test basic text cleaning."""
        text = "Hello World! This is a TEST."
        cleaned = cleaner.clean_text(text)
        assert cleaned == "hello world! this is a test."
    
    def test_remove_html_tags(self, cleaner):
        """Test HTML tag removal."""
        text = "<p>Hello <b>World</b></p>"
        cleaned = cleaner.clean_text(text)
        assert "<p>" not in cleaned
        assert "<b>" not in cleaned
        assert "hello world" in cleaned.lower()
    
    def test_remove_urls(self, cleaner):
        """Test URL removal."""
        text = "Visit https://example.com for more info"
        cleaned = cleaner.clean_text(text)
        assert "https://" not in cleaned
        assert "example.com" not in cleaned
    
    def test_remove_emails(self, cleaner):
        """Test email removal."""
        text = "Contact us at test@example.com"
        cleaned = cleaner.clean_text(text)
        assert "test@example.com" not in cleaned
    
    def test_remove_extra_whitespace(self, cleaner):
        """Test extra whitespace removal."""
        text = "Hello    World   Test"
        cleaned = cleaner.clean_text(text)
        assert "hello world test" == cleaned
    
    def test_clean_batch(self, cleaner):
        """Test batch text cleaning."""
        texts = ["Hello World", "Test Text", "Another Test"]
        cleaned = cleaner.clean_batch(texts)
        assert len(cleaned) == 3
        assert all(isinstance(text, str) for text in cleaned)
    
    def test_empty_string(self, cleaner):
        """Test cleaning empty string."""
        text = ""
        cleaned = cleaner.clean_text(text)
        assert cleaned == ""
    
    def test_none_input(self, cleaner):
        """Test cleaning None input."""
        cleaned = cleaner.clean_text(None)
        assert cleaned == ""
    
    def test_truncate_text(self, cleaner):
        """Test text truncation."""
        text = "a" * 1000
        truncated = cleaner.truncate_text(text, max_length=100)
        assert len(truncated) == 100


class TestBasicClean:
    """Test basic clean function."""
    
    def test_basic_clean_function(self):
        """Test the basic_clean convenience function."""
        text = "Hello World!"
        cleaned = basic_clean(text)
        assert "hello world!" == cleaned


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

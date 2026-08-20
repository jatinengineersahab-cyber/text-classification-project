"""
Helper functions for the text classification project.
"""

import json
import pickle
from pathlib import Path
from typing import Any


def save_json(data: Any, filepath: str) -> None:
    """Save data to a JSON file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_json(filepath: str) -> Any:
    """Load data from a JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: str) -> None:
    """Save data to a pickle file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: str) -> Any:
    """Load data from a pickle file."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def ensure_dir(filepath: str) -> None:
    """Ensure a directory exists."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

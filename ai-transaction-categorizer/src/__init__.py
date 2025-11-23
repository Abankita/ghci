"""
Package initialization for AI Transaction Categorizer
"""

__version__ = "1.0.0"
__author__ = "AI Transaction Categorizer Team"
__description__ = "Lightweight AI engine for intelligent transaction categorization in fintech applications"

# Import key components for easy access
from .models.categorizer import TransactionCategorizer, CategoryTrainer
from .data.processor import DataProcessor, TransactionDataset
from .utils.config import ConfigManager, get_config
from .utils.explainer import SHAPExplainer

__all__ = [
    "TransactionCategorizer",
    "CategoryTrainer", 
    "DataProcessor",
    "TransactionDataset",
    "ConfigManager",
    "get_config",
    "SHAPExplainer"
]
"""
Utilities package for AI Transaction Categorizer
Contains helper modules for model explanation, validation, and support functions
"""

# Import key utility classes for easy access
from .explainer import SHAPExplainer, create_simple_explainer

__all__ = [
    "SHAPExplainer",
    "create_simple_explainer"
]
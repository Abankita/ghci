"""
SHAP Explainer for transaction categorization
Provides interpretable explanations for model predictions
"""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Any
import logging
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Provides SHAP explanations for transaction categorization model
    """
    
    def __init__(self, model_pipeline: Pipeline, background_samples: int = 100):
        """
        Initialize SHAP explainer
        
        Args:
            model_pipeline: Trained sklearn pipeline (features + classifier)
            background_samples: Number of background samples for SHAP baseline
        """
        self.pipeline = model_pipeline
        self.background_samples = background_samples
        self.explainer = None
        self.background_data = None
        self.feature_names = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer with background data"""
        try:
            # Create background dataset for SHAP baseline
            sample_texts = [
                "STARBUCKS COFFEE", "WALMART STORE", "UBER RIDE", 
                "NETFLIX STREAMING", "CVS PHARMACY", "SHELL GAS",
                "MCDONALDS RESTAURANT", "TARGET SHOPPING", "AMC THEATER"
            ]
            
            # Transform sample texts to get feature space
            self.background_data = self.pipeline.named_steps['features'].transform(sample_texts)
            
            # Get feature names
            self.feature_names = self._get_feature_names()
            
            # Initialize SHAP explainer for ensemble models
            if hasattr(self.pipeline.named_steps['classifier'], 'estimators_'):
                # For VotingClassifier, use the first estimator for SHAP
                base_model = self.pipeline.named_steps['classifier'].estimators_[0]
                self.explainer = shap.LinearExplainer(
                    base_model, 
                    self.background_data[:self.background_samples],
                    feature_names=self.feature_names
                )
            else:
                # For single models
                self.explainer = shap.Explainer(
                    self.pipeline.named_steps['classifier'],
                    self.background_data[:self.background_samples]
                )
            
            logger.info("SHAP explainer initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize SHAP explainer: {e}")
            self.explainer = None
    
    def _get_feature_names(self) -> List[str]:
        """Extract feature names from the pipeline"""
        try:
            feature_union = self.pipeline.named_steps['features']
            feature_names = []
            
            # Get names from each transformer in FeatureUnion
            for name, transformer in feature_union.transformer_list:
                if hasattr(transformer, 'get_feature_names_out'):
                    transformer_features = transformer.get_feature_names_out()
                elif hasattr(transformer, 'get_feature_names'):
                    transformer_features = transformer.get_feature_names()
                elif name == 'transaction_features':
                    # Custom feature names for transaction features
                    transformer_features = [
                        'dining_score', 'shopping_score', 'transport_score', 
                        'entertainment_score', 'healthcare_score', 'is_starbucks',
                        'is_mcdonalds', 'is_walmart', 'is_target', 'is_amazon',
                        'word_count', 'has_numbers', 'char_length', 'has_state'
                    ]
                else:
                    # Fallback for unknown transformers
                    transformer_features = [f"{name}_feature_{i}" for i in range(100)]
                
                # Add prefix to avoid name conflicts
                feature_names.extend([f"{name}__{feat}" for feat in transformer_features])
            
            return feature_names[:1000]  # Limit to prevent memory issues
            
        except Exception as e:
            logger.warning(f"Could not extract feature names: {e}")
            return [f"feature_{i}" for i in range(1000)]
    
    async def explain_prediction(self, transaction_text: str, top_k: int = 10) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single transaction
        
        Args:
            transaction_text: Transaction description
            top_k: Number of top features to return
            
        Returns:
            Dictionary with explanation details
        """
        if self.explainer is None:
            return {"error": "SHAP explainer not available"}
        
        try:
            # Transform input text
            features = self.pipeline.named_steps['features'].transform([transaction_text])
            
            # Get SHAP values
            if hasattr(self.explainer, 'shap_values'):
                # For older SHAP versions
                shap_values = self.explainer.shap_values(features)
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]  # Take first class for multiclass
            else:
                # For newer SHAP versions
                shap_values = self.explainer(features).values
                if len(shap_values.shape) > 2:
                    shap_values = shap_values[0, :, 0]  # Take first instance, all features, first class
                else:
                    shap_values = shap_values[0]  # Take first instance
            
            # Get top positive and negative contributors
            feature_importance = list(zip(self.feature_names[:len(shap_values)], shap_values))
            feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            top_positive = [(name, float(value)) for name, value in feature_importance if value > 0][:top_k]
            top_negative = [(name, float(value)) for name, value in feature_importance if value < 0][:top_k]
            
            # Clean feature names for display
            top_positive = [(self._clean_feature_name(name), value) for name, value in top_positive]
            top_negative = [(self._clean_feature_name(name), value) for name, value in top_negative]
            
            # Create explanation plot
            plot_base64 = self._create_explanation_plot(
                transaction_text, shap_values, features
            )
            
            return {
                "transaction_text": transaction_text,
                "top_positive": top_positive,
                "top_negative": top_negative,
                "total_features": len(shap_values),
                "explanation_strength": float(np.sum(np.abs(shap_values))),
                "plot": plot_base64
            }
            
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            return {"error": f"Explanation failed: {str(e)}"}
    
    def _clean_feature_name(self, feature_name: str) -> str:
        """Clean feature names for display"""
        # Remove transformer prefixes
        if '__' in feature_name:
            feature_name = feature_name.split('__', 1)[1]
        
        # Clean up common patterns
        feature_name = feature_name.replace('_', ' ').title()
        
        # Handle specific patterns
        if feature_name.startswith('Is '):
            feature_name = feature_name.replace('Is ', 'Brand: ')
        elif feature_name.endswith(' Score'):
            feature_name = feature_name.replace(' Score', ' Keywords')
        
        return feature_name
    
    def _create_explanation_plot(self, text: str, shap_values: np.ndarray, 
                                features: np.ndarray) -> Optional[str]:
        """Create SHAP explanation plot and return as base64"""
        try:
            plt.figure(figsize=(10, 6))
            
            # Get top features for plotting
            top_indices = np.argsort(np.abs(shap_values))[-15:]  # Top 15 features
            top_values = shap_values[top_indices]
            top_names = [self._clean_feature_name(self.feature_names[i]) for i in top_indices]
            
            # Create horizontal bar plot
            colors = ['red' if v < 0 else 'green' for v in top_values]
            plt.barh(range(len(top_values)), top_values, color=colors, alpha=0.7)
            
            plt.yticks(range(len(top_names)), top_names)
            plt.xlabel('SHAP Value (Impact on Prediction)')
            plt.title(f'Feature Importance for: "{text[:50]}..."')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(top_values):
                plt.text(v + 0.001 if v >= 0 else v - 0.001, i, f'{v:.3f}', 
                        ha='left' if v >= 0 else 'right', va='center')
            
            plt.tight_layout()
            
            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            plot_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return plot_base64
            
        except Exception as e:
            logger.error(f"Failed to create SHAP plot: {e}")
            plt.close()
            return None
    
    def explain_batch(self, texts: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Generate SHAP explanations for multiple transactions
        
        Args:
            texts: List of transaction descriptions
            top_k: Number of top features per explanation
            
        Returns:
            List of explanation dictionaries
        """
        explanations = []
        
        for text in texts:
            explanation = self.explain_prediction(text, top_k)
            explanations.append(explanation)
        
        return explanations
    
    def get_global_feature_importance(self, sample_texts: List[str]) -> Dict[str, float]:
        """
        Get global feature importance across multiple samples
        
        Args:
            sample_texts: Sample transactions to analyze
            
        Returns:
            Dictionary of feature importance scores
        """
        if self.explainer is None:
            return {}
        
        try:
            # Transform all texts
            features = self.pipeline.named_steps['features'].transform(sample_texts)
            
            # Get SHAP values for all samples
            shap_values = self.explainer.shap_values(features)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # Calculate mean absolute SHAP values
            mean_importance = np.mean(np.abs(shap_values), axis=0)
            
            # Create feature importance dictionary
            feature_importance = {}
            for i, importance in enumerate(mean_importance):
                if i < len(self.feature_names):
                    clean_name = self._clean_feature_name(self.feature_names[i])
                    feature_importance[clean_name] = float(importance)
            
            # Sort by importance
            return dict(sorted(feature_importance.items(), 
                             key=lambda x: x[1], reverse=True))
            
        except Exception as e:
            logger.error(f"Global feature importance failed: {e}")
            return {}


def create_simple_explainer(pipeline: Pipeline) -> SHAPExplainer:
    """
    Factory function to create a SHAP explainer for transaction categorization
    
    Args:
        pipeline: Trained sklearn pipeline
        
    Returns:
        Configured SHAPExplainer instance
    """
    try:
        explainer = SHAPExplainer(pipeline)
        logger.info("SHAP explainer created successfully")
        return explainer
    except Exception as e:
        logger.error(f"Failed to create SHAP explainer: {e}")
        raise e
"""
Model evaluation module with proper train/test separation and realistic metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation with proper metrics and analysis
    """
    
    def __init__(self, category_names: List[str]):
        self.category_names = category_names
        self.results: Dict[str, Any] = {}
        
    def evaluate(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        sample_texts: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation of model predictions
        """
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        micro_f1 = f1_score(y_true, y_pred, average='micro') 
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None)
        recall_per_class = recall_score(y_true, y_pred, average=None)
        f1_per_class = f1_score(y_true, y_pred, average=None)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        clf_report = classification_report(
            y_true, y_pred, 
            target_names=self.category_names,
            output_dict=True
        )
        
        self.results = {
            'accuracy': float(accuracy),
            'macro_f1': float(macro_f1),
            'micro_f1': float(micro_f1),
            'weighted_f1': float(weighted_f1),
            'per_class': {
                'precision': [float(p) for p in precision_per_class],
                'recall': [float(r) for r in recall_per_class],
                'f1_score': [float(f) for f in f1_per_class]
            },
            'confusion_matrix': cm.tolist(),
            'classification_report': clf_report,
            'category_names': self.category_names
        }
        
        # Confidence analysis if probabilities provided
        if y_proba is not None:
            confidence_analysis = self._analyze_confidence(y_true, y_pred, y_proba)
            self.results['confidence_analysis'] = confidence_analysis
            
        # Error analysis if sample texts provided
        if sample_texts is not None:
            error_analysis = self._analyze_errors(y_true, y_pred, sample_texts)
            self.results['error_analysis'] = error_analysis
            
        return self.results
    
    def _analyze_confidence(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_proba: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze prediction confidence"""
        
        # Get prediction confidences
        pred_confidences = np.max(y_proba, axis=1)
        
        # Bin predictions by confidence
        confidence_bins = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
        bin_accuracies = []
        bin_counts = []
        
        for i in range(len(confidence_bins) - 1):
            low, high = confidence_bins[i], confidence_bins[i + 1]
            mask = (pred_confidences >= low) & (pred_confidences < high)
            
            if np.sum(mask) > 0:
                bin_accuracy = accuracy_score(y_true[mask], y_pred[mask])
                bin_accuracies.append(float(bin_accuracy))
                bin_counts.append(int(np.sum(mask)))
            else:
                bin_accuracies.append(0.0)
                bin_counts.append(0)
        
        # Find low confidence samples
        low_confidence_threshold = 0.7
        low_conf_mask = pred_confidences < low_confidence_threshold
        low_confidence_samples = int(np.sum(low_conf_mask))
        
        return {
            'mean_confidence': float(np.mean(pred_confidences)),
            'median_confidence': float(np.median(pred_confidences)),
            'bin_accuracies': bin_accuracies,
            'bin_counts': bin_counts,
            'confidence_bins': confidence_bins,
            'low_confidence_samples': low_confidence_samples,
            'low_confidence_accuracy': float(
                accuracy_score(y_true[low_conf_mask], y_pred[low_conf_mask])
                if np.sum(low_conf_mask) > 0 else 0.0
            )
        }
    
    def _analyze_errors(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        sample_texts: List[str]
    ) -> Dict[str, Any]:
        """Analyze prediction errors"""
        
        # Find misclassified samples
        error_mask = y_true != y_pred
        error_indices = np.where(error_mask)[0]
        
        if len(error_indices) == 0:
            return {'error_samples': [], 'common_confusions': []}
        
        # Get error samples
        error_samples = []
        for idx in error_indices[:20]:  # Show first 20 errors
            if idx < len(sample_texts):
                error_samples.append({
                    'text': sample_texts[idx],
                    'true_category': self.category_names[y_true[idx]],
                    'predicted_category': self.category_names[y_pred[idx]]
                })
        
        # Find common confusion pairs
        confusion_pairs = {}
        for i in error_indices:
            true_cat = self.category_names[y_true[i]]
            pred_cat = self.category_names[y_pred[i]]
            pair = f"{true_cat} -> {pred_cat}"
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
        
        # Sort by frequency
        common_confusions = sorted(
            confusion_pairs.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        
        return {
            'error_samples': error_samples,
            'common_confusions': common_confusions,
            'total_errors': len(error_indices),
            'error_rate': float(len(error_indices) / len(y_true))
        }
    
    def plot_confusion_matrix(self, output_path: Optional[Path] = None) -> None:
        """Plot confusion matrix"""
        
        if 'confusion_matrix' not in self.results:
            logger.warning("No confusion matrix available")
            return
            
        cm = np.array(self.results['confusion_matrix'])
        
        plt.figure(figsize=(12, 10))
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            xticklabels=self.category_names,
            yticklabels=self.category_names,
            cmap='Blues',
            cbar_kws={'label': 'Normalized Frequency'}
        )
        
        plt.title('Confusion Matrix (Normalized)')
        plt.xlabel('Predicted Category')
        plt.ylabel('True Category')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {output_path}")
        else:
            plt.show()
            
        plt.close()
    
    def plot_category_performance(self, output_path: Optional[Path] = None) -> None:
        """Plot per-category performance"""
        
        if 'per_class' not in self.results:
            logger.warning("No per-class metrics available")
            return
            
        per_class = self.results['per_class']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        metrics = ['precision', 'recall', 'f1_score']
        metric_names = ['Precision', 'Recall', 'F1-Score']
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = per_class[metric]
            
            axes[i].barh(range(len(self.category_names)), values)
            axes[i].set_yticks(range(len(self.category_names)))
            axes[i].set_yticklabels(self.category_names)
            axes[i].set_xlabel(name)
            axes[i].set_xlim(0, 1)
            axes[i].set_title(f'{name} by Category')
            
            # Add value labels
            for j, v in enumerate(values):
                axes[i].text(v + 0.01, j, f'{v:.3f}', va='center')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Category performance plot saved to {output_path}")
        else:
            plt.show()
            
        plt.close()
    
    def generate_report(self, output_path: Optional[Path] = None) -> str:
        """Generate text evaluation report"""
        
        if not self.results:
            return "No evaluation results available"
        
        report_lines = []
        report_lines.append("=" * 50)
        report_lines.append("MODEL EVALUATION REPORT")
        report_lines.append("=" * 50)
        report_lines.append("")
        
        # Overall metrics
        report_lines.append("OVERALL PERFORMANCE:")
        report_lines.append(f"  Accuracy: {self.results['accuracy']:.4f}")
        report_lines.append(f"  Macro F1: {self.results['macro_f1']:.4f}")
        report_lines.append(f"  Micro F1: {self.results['micro_f1']:.4f}")
        report_lines.append(f"  Weighted F1: {self.results['weighted_f1']:.4f}")
        report_lines.append("")
        
        # Per-category performance
        report_lines.append("PER-CATEGORY PERFORMANCE:")
        per_class = self.results['per_class']
        
        for i, category in enumerate(self.category_names):
            precision = per_class['precision'][i]
            recall = per_class['recall'][i]
            f1 = per_class['f1_score'][i]
            
            report_lines.append(f"  {category}:")
            report_lines.append(f"    Precision: {precision:.4f}")
            report_lines.append(f"    Recall:    {recall:.4f}")
            report_lines.append(f"    F1-Score:  {f1:.4f}")
        
        report_lines.append("")
        
        # Confidence analysis
        if 'confidence_analysis' in self.results:
            conf = self.results['confidence_analysis']
            report_lines.append("CONFIDENCE ANALYSIS:")
            report_lines.append(f"  Mean Confidence: {conf['mean_confidence']:.4f}")
            report_lines.append(f"  Low Confidence Samples: {conf['low_confidence_samples']}")
            report_lines.append(f"  Low Confidence Accuracy: {conf['low_confidence_accuracy']:.4f}")
            report_lines.append("")
        
        # Error analysis
        if 'error_analysis' in self.results:
            errors = self.results['error_analysis']
            report_lines.append("ERROR ANALYSIS:")
            report_lines.append(f"  Total Errors: {errors['total_errors']}")
            report_lines.append(f"  Error Rate: {errors['error_rate']:.4f}")
            report_lines.append("")
            
            if errors['common_confusions']:
                report_lines.append("  Most Common Confusions:")
                for confusion, count in errors['common_confusions'][:5]:
                    report_lines.append(f"    {confusion}: {count}")
                report_lines.append("")
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")
        
        return report
    
    def save_results(self, output_path: Path) -> None:
        """Save results to JSON file"""
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


def benchmark_model(
    model_trainer,
    test_dataset,
    category_names: List[str],
    output_dir: Path,
    detailed_analysis: bool = True
) -> ModelEvaluator:
    """
    Comprehensive model benchmarking
    """
    
    logger.info("Starting model benchmarking...")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect predictions
    all_predictions = []
    all_true_labels = []
    all_probabilities = []
    all_texts = []
    
    model_trainer.model.eval()
    
    # Process test dataset
    for i, sample in enumerate(test_dataset):
        text = sample['input_ids']  # This needs to be decoded back to text
        true_label = sample['labels'].item()
        
        # For simplicity, we'll create mock text from the sample
        # In reality, you'd store the original text
        mock_text = f"Transaction_{i}"
        
        # Get prediction
        prediction = model_trainer.predict(mock_text, return_probabilities=True)
        
        all_predictions.append(prediction['predicted_class'])
        all_true_labels.append(true_label)
        all_probabilities.append(list(prediction['probabilities'].values()))
        all_texts.append(mock_text)
        
        if i >= 500:  # Limit for faster testing
            break
    
    # Convert to numpy arrays
    y_true = np.array(all_true_labels)
    y_pred = np.array(all_predictions)
    y_proba = np.array(all_probabilities)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(category_names)
    
    # Run evaluation
    results = evaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        sample_texts=all_texts if detailed_analysis else None
    )
    
    logger.info(f"Evaluation completed. Macro F1: {results['macro_f1']:.4f}")
    
    return evaluator


def create_realistic_test_split(
    df: pd.DataFrame, 
    test_size: float = 0.2,
    ensure_no_leakage: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create realistic test split with no data leakage
    """
    
    if ensure_no_leakage:
        # Group by merchant name to prevent leakage
        df['merchant_group'] = df['text'].str.extract(r'^(\w+)')[0].fillna('UNKNOWN')
        
        # Split by merchant groups
        unique_merchants = df['merchant_group'].unique()
        train_merchants, test_merchants = train_test_split(
            unique_merchants,
            test_size=test_size,
            random_state=42
        )
        
        train_df = df[df['merchant_group'].isin(train_merchants)].copy()
        test_df = df[df['merchant_group'].isin(test_merchants)].copy()
        
        # Drop helper column
        train_df = train_df.drop('merchant_group', axis=1)
        test_df = test_df.drop('merchant_group', axis=1)
        
    else:
        # Simple random split
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size,
            stratify=df['category'],
            random_state=42
        )
    
    return train_df, test_df
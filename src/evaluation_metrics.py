"""
Comprehensive Evaluation Metrics for Multi-Domain Aspect-Based Sentiment Analysis
This module provides detailed evaluation metrics and cross-domain analysis.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import torch
from torch.nn import functional as F

class MultiDomainEvaluator:
    """Comprehensive evaluator for multi-domain aspect-based sentiment analysis."""
    
    def __init__(self, label_names: List[str] = None, domain_names: List[str] = None):
        self.label_names = label_names or ['Negative', 'Neutral', 'Positive']
        self.domain_names = domain_names or ['Education', 'Finance']
        self.results = {}
    
    def compute_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Compute basic classification metrics."""
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'support_per_class': support_per_class
        }
    
    def compute_domain_specific_metrics(self, 
                                      y_true: np.ndarray, 
                                      y_pred: np.ndarray, 
                                      domain_ids: np.ndarray) -> Dict:
        """Compute metrics for each domain separately."""
        domain_metrics = {}
        
        for domain_id, domain_name in enumerate(self.domain_names):
            domain_mask = domain_ids == domain_id
            if np.sum(domain_mask) > 0:
                domain_y_true = y_true[domain_mask]
                domain_y_pred = y_pred[domain_mask]
                
                domain_metrics[domain_name] = self.compute_basic_metrics(domain_y_true, domain_y_pred)
        
        return domain_metrics
    
    def compute_aspect_aware_metrics(self, 
                                   y_true: np.ndarray, 
                                   y_pred: np.ndarray,
                                   aspect_predictions: np.ndarray,
                                   aspect_weights: np.ndarray) -> Dict:
        """Compute aspect-aware evaluation metrics."""
        # Weight predictions by aspect importance
        weighted_predictions = y_pred * aspect_weights
        
        # Aspect accuracy (how well we predict when aspect is important)
        high_importance_mask = aspect_weights > np.percentile(aspect_weights, 75)
        if np.sum(high_importance_mask) > 0:
            aspect_accuracy = accuracy_score(
                y_true[high_importance_mask], 
                y_pred[high_importance_mask]
            )
        else:
            aspect_accuracy = 0.0
        
        # Aspect-weighted F1
        aspect_f1 = f1_score(y_true, y_pred, sample_weight=aspect_weights, average='weighted')
        
        return {
            'aspect_accuracy': aspect_accuracy,
            'aspect_weighted_f1': aspect_f1,
            'mean_aspect_weight': np.mean(aspect_weights),
            'aspect_weight_std': np.std(aspect_weights)
        }
    
    def compute_cross_domain_metrics(self, 
                                   y_true: np.ndarray, 
                                   y_pred: np.ndarray,
                                   domain_ids: np.ndarray) -> Dict:
        """Compute cross-domain generalization metrics."""
        # Train on one domain, test on another
        cross_domain_results = {}
        
        for train_domain in range(len(self.domain_names)):
            for test_domain in range(len(self.domain_names)):
                if train_domain != test_domain:
                    train_mask = domain_ids == train_domain
                    test_mask = domain_ids == test_domain
                    
                    if np.sum(train_mask) > 0 and np.sum(test_mask) > 0:
                        train_accuracy = accuracy_score(y_true[train_mask], y_pred[train_mask])
                        test_accuracy = accuracy_score(y_true[test_mask], y_pred[test_mask])
                        
                        cross_domain_results[f"{self.domain_names[train_domain]}_to_{self.domain_names[test_domain]}"] = {
                            'train_accuracy': train_accuracy,
                            'test_accuracy': test_accuracy,
                            'generalization_gap': train_accuracy - test_accuracy
                        }
        
        return cross_domain_results
    
    def create_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              title: str = "Confusion Matrix") -> plt.Figure:
        """Create and return a confusion matrix plot."""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.label_names, yticklabels=self.label_names, ax=ax)
        ax.set_title(title)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        
        return fig
    
    def create_domain_comparison_plot(self, domain_metrics: Dict) -> plt.Figure:
        """Create a comparison plot across domains."""
        domains = list(domain_metrics.keys())
        metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(domains))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [domain_metrics[domain][metric] for domain in domains]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Domain')
        ax.set_ylabel('Score')
        ax.set_title('Performance Comparison Across Domains')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(domains)
        ax.legend()
        ax.set_ylim(0, 1)
        
        return fig
    
    def create_aspect_importance_plot(self, aspect_weights: np.ndarray, 
                                    domain_ids: np.ndarray) -> plt.Figure:
        """Create a plot showing aspect importance across domains."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for domain_id, domain_name in enumerate(self.domain_names):
            domain_mask = domain_ids == domain_id
            if np.sum(domain_mask) > 0:
                domain_weights = aspect_weights[domain_mask]
                ax.hist(domain_weights, alpha=0.7, label=domain_name, bins=20)
        
        ax.set_xlabel('Aspect Importance Weight')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Aspect Importance Across Domains')
        ax.legend()
        
        return fig
    
    def generate_detailed_report(self, 
                               y_true: np.ndarray, 
                               y_pred: np.ndarray,
                               domain_ids: np.ndarray,
                               aspect_weights: Optional[np.ndarray] = None) -> Dict:
        """Generate a comprehensive evaluation report."""
        report = {}
        
        # Overall metrics
        report['overall'] = self.compute_basic_metrics(y_true, y_pred)
        
        # Domain-specific metrics
        report['domain_specific'] = self.compute_domain_specific_metrics(y_true, y_pred, domain_ids)
        
        # Cross-domain metrics
        report['cross_domain'] = self.compute_cross_domain_metrics(y_true, y_pred, domain_ids)
        
        # Aspect-aware metrics (if available)
        if aspect_weights is not None:
            report['aspect_aware'] = self.compute_aspect_aware_metrics(
                y_true, y_pred, y_pred, aspect_weights
            )
        
        # Classification report
        report['classification_report'] = classification_report(
            y_true, y_pred, target_names=self.label_names, output_dict=True
        )
        
        return report
    
    def print_summary(self, report: Dict):
        """Print a formatted summary of the evaluation results."""
        print("=" * 80)
        print("MULTI-DOMAIN ASPECT-BASED SENTIMENT ANALYSIS EVALUATION")
        print("=" * 80)
        
        # Overall performance
        overall = report['overall']
        print(f"\nOVERALL PERFORMANCE:")
        print(f"Accuracy: {overall['accuracy']:.4f}")
        print(f"Precision (Weighted): {overall['precision_weighted']:.4f}")
        print(f"Recall (Weighted): {overall['recall_weighted']:.4f}")
        print(f"F1-Score (Weighted): {overall['f1_weighted']:.4f}")
        
        # Domain-specific performance
        print(f"\nDOMAIN-SPECIFIC PERFORMANCE:")
        for domain, metrics in report['domain_specific'].items():
            print(f"\n{domain}:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1-Score: {metrics['f1_weighted']:.4f}")
        
        # Cross-domain generalization
        print(f"\nCROSS-DOMAIN GENERALIZATION:")
        for transfer, metrics in report['cross_domain'].items():
            print(f"{transfer}:")
            print(f"  Train Accuracy: {metrics['train_accuracy']:.4f}")
            print(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
            print(f"  Generalization Gap: {metrics['generalization_gap']:.4f}")
        
        # Aspect-aware metrics (if available)
        if 'aspect_aware' in report:
            aspect = report['aspect_aware']
            print(f"\nASPECT-AWARE METRICS:")
            print(f"Aspect Accuracy: {aspect['aspect_accuracy']:.4f}")
            print(f"Aspect-Weighted F1: {aspect['aspect_weighted_f1']:.4f}")
            print(f"Mean Aspect Weight: {aspect['mean_aspect_weight']:.4f}")

class ModelEvaluator:
    """High-level model evaluator that integrates with training pipeline."""
    
    def __init__(self, model, tokenizer, device='cpu'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.multi_domain_evaluator = MultiDomainEvaluator()
    
    def evaluate_model(self, test_dataset, domain_mapping: Dict[str, int]) -> Dict:
        """Evaluate the model on test dataset."""
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_domain_ids = []
        all_aspect_weights = []
        
        with torch.no_grad():
            for batch in test_dataset:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                aspect_ids = batch.get('aspect_ids', input_ids).to(self.device)
                domain_ids = batch.get('domain_ids', torch.zeros(len(input_ids))).to(self.device)
                labels = batch['label'].to(self.device)
                
                # Get predictions
                outputs = self.model(input_ids, attention_mask, aspect_ids, domain_ids)
                
                predictions = torch.argmax(outputs['sentiment_logits'], dim=-1)
                aspect_weights = outputs.get('aspect_weights', torch.ones(len(predictions)))
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_domain_ids.extend(domain_ids.cpu().numpy())
                all_aspect_weights.extend(aspect_weights.cpu().numpy())
        
        # Generate comprehensive report
        report = self.multi_domain_evaluator.generate_detailed_report(
            np.array(all_labels),
            np.array(all_predictions),
            np.array(all_domain_ids),
            np.array(all_aspect_weights)
        )
        
        return report

def main():
    """Example usage of the evaluation metrics."""
    # Create dummy data for testing
    np.random.seed(42)
    n_samples = 1000
    
    y_true = np.random.randint(0, 3, n_samples)
    y_pred = np.random.randint(0, 3, n_samples)
    domain_ids = np.random.randint(0, 2, n_samples)
    aspect_weights = np.random.uniform(0, 1, n_samples)
    
    # Initialize evaluator
    evaluator = MultiDomainEvaluator()
    
    # Generate report
    report = evaluator.generate_detailed_report(y_true, y_pred, domain_ids, aspect_weights)
    
    # Print summary
    evaluator.print_summary(report)
    
    # Create visualizations
    fig1 = evaluator.create_confusion_matrix(y_true, y_pred)
    fig2 = evaluator.create_domain_comparison_plot(report['domain_specific'])
    fig3 = evaluator.create_aspect_importance_plot(aspect_weights, domain_ids)
    
    # Save plots
    fig1.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    fig2.savefig('domain_comparison.png', dpi=300, bbox_inches='tight')
    fig3.savefig('aspect_importance.png', dpi=300, bbox_inches='tight')
    
    print("\nVisualizations saved as PNG files.")

if __name__ == "__main__":
    main()

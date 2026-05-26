"""Evaluation metrics for model performance"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    auc, precision_recall_curve
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Evaluate model predictions"""
    
    @staticmethod
    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_pred_proba: np.ndarray = None) -> dict:
        """
        Compute evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels (0 or 1)
            y_pred_proba: Predicted probabilities
        
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    @staticmethod
    def print_report(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model"):
        """
        Print classification report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"Classification Report - {model_name}")
        logger.info(f"{'='*50}")
        logger.info("\n" + classification_report(y_true, y_pred))
    
    @staticmethod
    def confusion_matrix_info(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        Get confusion matrix information
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Confusion matrix metrics
        """
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        return {
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        }
    
    @staticmethod
    def roc_curve_data(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict:
        """
        Get ROC curve data
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
        
        Returns:
            ROC curve metrics
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        return {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            'auc': roc_auc
        }
    
    @staticmethod
    def precision_recall_data(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict:
        """
        Get precision-recall curve data
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
        
        Returns:
            Precision-recall curve metrics
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        return {
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds,
            'auc': pr_auc
        }

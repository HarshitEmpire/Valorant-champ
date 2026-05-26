"""Training pipeline for all models"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging

from src.models.sklearn_model import SklearnPredictor
from src.models.tensorflow_model import TensorFlowPredictor
from src.models.pytorch_model import PyTorchPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, val_size: float = 0.1):
    """
    Prepare train/validation/test splits
    
    Args:
        X: Features
        y: Labels
        test_size: Test split size
        val_size: Validation split size
    
    Returns:
        Train, validation, and test sets
    """
    # Split train and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Split train and validation
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
    )
    
    logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def scale_data(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    """
    Scale features
    
    Args:
        X_train: Training features
        X_val: Validation features
        X_test: Test features
    
    Returns:
        Scaled arrays
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def train_sklearn(X: pd.DataFrame, y: pd.Series, model_type: str = 'random_forest'):
    """
    Train scikit-learn model
    
    Args:
        X: Features
        y: Labels
        model_type: Type of model
    
    Returns:
        Trained model
    """
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_data(X, y)
    X_train_scaled, X_val_scaled, X_test_scaled, _ = scale_data(X_train, X_val, X_test)
    
    model = SklearnPredictor(model_type=model_type)
    model.train(X_train_scaled, y_train.values)
    
    # Cross-validation
    cv_results = model.cross_validate(X_train_scaled, y_train.values)
    
    # Evaluation
    train_score = model.model.score(X_train_scaled, y_train.values)
    val_score = model.model.score(X_val_scaled, y_val.values)
    test_score = model.model.score(X_test_scaled, y_test.values)
    
    logger.info(f"Sklearn {model_type} - Train: {train_score:.4f}, Val: {val_score:.4f}, Test: {test_score:.4f}")
    
    return model

def train_tensorflow(X: pd.DataFrame, y: pd.Series, epochs: int = 50):
    """
    Train TensorFlow model
    
    Args:
        X: Features
        y: Labels
        epochs: Number of epochs
    
    Returns:
        Trained model
    """
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_data(X, y)
    X_train_scaled, X_val_scaled, X_test_scaled, _ = scale_data(X_train, X_val, X_test)
    
    model = TensorFlowPredictor(input_dim=X_train_scaled.shape[1])
    model.train(
        X_train_scaled, y_train.values,
        X_val_scaled, y_val.values,
        epochs=epochs
    )
    
    # Evaluation
    test_metrics = model.evaluate(X_test_scaled, y_test.values)
    logger.info(f"TensorFlow Test Metrics: {test_metrics}")
    
    return model

def train_pytorch(X: pd.DataFrame, y: pd.Series, epochs: int = 50):
    """
    Train PyTorch model
    
    Args:
        X: Features
        y: Labels
        epochs: Number of epochs
    
    Returns:
        Trained model
    """
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_data(X, y)
    X_train_scaled, X_val_scaled, X_test_scaled, _ = scale_data(X_train, X_val, X_test)
    
    model = PyTorchPredictor(input_dim=X_train_scaled.shape[1])
    model.train_model(
        X_train_scaled, y_train.values,
        X_val_scaled, y_val.values,
        epochs=epochs
    )
    
    # Predictions on test set
    test_predictions = model.predict(X_test_scaled)
    test_accuracy = np.mean((test_predictions > 0.5) == y_test.values)
    
    logger.info(f"PyTorch Test Accuracy: {test_accuracy:.4f}")
    
    return model

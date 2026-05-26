"""TensorFlow/Keras models for Valorant win/loss prediction"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TensorFlowPredictor:
    """TensorFlow based predictor model"""
    
    def __init__(self, input_dim: int, hidden_layers: list = None):
        """
        Initialize TensorFlow model
        
        Args:
            input_dim: Number of input features
            hidden_layers: List of hidden layer sizes
        """
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers or [128, 64, 32]
        self.model = self._create_model()
        self.history = None
    
    def _create_model(self) -> models.Sequential:
        """
        Create TensorFlow model architecture
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=(self.input_dim,)))
        
        # Hidden layers with dropout
        for hidden_size in self.hidden_layers:
            model.add(layers.Dense(hidden_size, activation='relu'))
            model.add(layers.BatchNormalization())
            model.add(layers.Dropout(0.3))
        
        # Output layer (binary classification)
        model.add(layers.Dense(1, activation='sigmoid'))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.AUC()]
        )
        
        logger.info("TensorFlow model created")
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 50, batch_size: int = 32):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
        """
        logger.info("Starting TensorFlow model training...")
        
        # Define callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        logger.info("Training completed")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
        
        Returns:
            Predicted probabilities
        """
        return self.model.predict(X, verbose=0).flatten()
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set
        
        Args:
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Evaluation metrics
        """
        loss, accuracy, auc = self.model.evaluate(X_test, y_test, verbose=0)
        
        result = {
            'loss': loss,
            'accuracy': accuracy,
            'auc': auc
        }
        
        logger.info(f"Test metrics - Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
        return result
    
    def save(self, filepath: str):
        """
        Save the model
        
        Args:
            filepath: Path to save the model
        """
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """
        Load a saved model
        
        Args:
            filepath: Path to the saved model
        
        Returns:
            Loaded model
        """
        model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model

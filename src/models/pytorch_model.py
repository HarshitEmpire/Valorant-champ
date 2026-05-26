"""PyTorch models for Valorant win/loss prediction"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PyTorchPredictor(nn.Module):
    """PyTorch neural network for win/loss prediction"""
    
    def __init__(self, input_dim: int, hidden_layers: list = None, dropout_rate: float = 0.3):
        """
        Initialize PyTorch model
        
        Args:
            input_dim: Number of input features
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate
        """
        super(PyTorchPredictor, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers or [128, 64, 32]
        self.dropout_rate = dropout_rate
        
        # Build network
        layers_list = []
        prev_dim = input_dim
        
        for hidden_size in self.hidden_layers:
            layers_list.append(nn.Linear(prev_dim, hidden_size))
            layers_list.append(nn.ReLU())
            layers_list.append(nn.BatchNorm1d(hidden_size))
            layers_list.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_size
        
        # Output layer
        layers_list.append(nn.Linear(prev_dim, 1))
        layers_list.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers_list)
        
        logger.info(f"PyTorch model created with architecture: {input_dim} -> {' -> '.join(map(str, self.hidden_layers))} -> 1")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor
        
        Returns:
            Output predictions
        """
        return self.network(x)
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                    X_val: np.ndarray = None, y_val: np.ndarray = None,
                    epochs: int = 50, batch_size: int = 32, learning_rate: float = 0.001):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Validation data
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val)
            y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Loss and optimizer
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        logger.info("Starting PyTorch model training...")
        
        for epoch in range(epochs):
            # Training
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = self(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            if val_loader is not None:
                val_loss = 0.0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        outputs = self(X_batch)
                        loss = criterion(outputs, y_batch)
                        val_loss += loss.item()
                val_loss /= len(val_loader)
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}")
        
        logger.info("Training completed")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
        
        Returns:
            Predicted probabilities
        """
        self.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            outputs = self(X_tensor)
            return outputs.numpy().flatten()
    
    def save(self, filepath: str):
        """
        Save the model
        
        Args:
            filepath: Path to save the model
        """
        torch.save(self.state_dict(), filepath)
        logger.info(f"Model saved to {filepath}")
    
    @staticmethod
    def load(input_dim: int, filepath: str, hidden_layers: list = None):
        """
        Load a saved model
        
        Args:
            input_dim: Number of input features
            filepath: Path to the saved model
            hidden_layers: List of hidden layer sizes
        
        Returns:
            Loaded model
        """
        model = PyTorchPredictor(input_dim, hidden_layers)
        model.load_state_dict(torch.load(filepath))
        logger.info(f"Model loaded from {filepath}")
        return model

"""Main predictor interface for match predictions"""

import numpy as np
import pandas as pd
from typing import Dict, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Predictor:
    """Main interface for making predictions"""
    
    def __init__(self, model, scaler=None, feature_names=None):
        """
        Initialize predictor
        
        Args:
            model: Trained model
            scaler: StandardScaler for feature scaling
            feature_names: List of feature names
        """
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
    
    def predict(self, match_data: Union[Dict, pd.DataFrame]) -> Dict:
        """
        Make prediction for a match
        
        Args:
            match_data: Match features (dictionary or DataFrame row)
        
        Returns:
            Prediction with probabilities
        """
        # Convert to DataFrame if dict
        if isinstance(match_data, dict):
            match_data = pd.DataFrame([match_data])
        
        # Ensure correct shape
        if len(match_data.shape) == 1:
            match_data = match_data.to_frame().T
        
        # Scale features if scaler is available
        if self.scaler is not None:
            features = self.scaler.transform(match_data)
        else:
            features = match_data.values
        
        # Make prediction
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
            win_probability = probabilities[1]
        else:
            win_probability = self.model.predict(features)[0]
        
        prediction = {
            'team1_win_probability': float(1 - win_probability),
            'team2_win_probability': float(win_probability),
            'predicted_winner': 'team2' if win_probability > 0.5 else 'team1',
            'confidence': float(abs(win_probability - 0.5) * 2)
        }
        
        return prediction
    
    def predict_batch(self, matches_data: pd.DataFrame) -> list:
        """
        Make predictions for multiple matches
        
        Args:
            matches_data: DataFrame with match features
        
        Returns:
            List of predictions
        """
        predictions = []
        for idx, row in matches_data.iterrows():
            prediction = self.predict(row)
            predictions.append(prediction)
        
        return predictions
    
    def get_feature_importance(self) -> Dict:
        """
        Get feature importance from model if available
        
        Returns:
            Dictionary with feature names and importances
        """
        if not hasattr(self.model, 'feature_importances_'):
            logger.warning("Model does not support feature importance")
            return {}
        
        if self.feature_names is None:
            logger.warning("Feature names not provided")
            return {}
        
        importances = self.model.feature_importances_
        
        # Create mapping
        feature_importance_dict = {
            name: importance
            for name, importance in zip(self.feature_names, importances)
        }
        
        # Sort by importance
        return dict(sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True))

"""Scikit-learn models for Valorant win/loss prediction"""

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, GridSearchCV
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SklearnPredictor:
    """Scikit-learn based predictor models"""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the model
        
        Args:
            model_type: Type of model ('random_forest', 'gradient_boosting', 'logistic_regression', 'svm', 'ensemble')
        """
        self.model_type = model_type
        self.model = self._create_model()
    
    def _create_model(self):
        """
        Create the specified model
        
        Returns:
            Initialized model
        """
        if self.model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
        
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        
        elif self.model_type == 'logistic_regression':
            return LogisticRegression(
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            )
        
        elif self.model_type == 'svm':
            return SVC(
                kernel='rbf',
                probability=True,
                random_state=42
            )
        
        elif self.model_type == 'ensemble':
            rf = RandomForestClassifier(n_estimators=50, random_state=42)
            gb = GradientBoostingClassifier(n_estimators=50, random_state=42)
            lr = LogisticRegression(max_iter=1000, random_state=42)
            
            return VotingClassifier(
                estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
                voting='soft'
            )
        
        else:
            logger.warning(f"Unknown model type {self.model_type}, using Random Forest")
            return RandomForestClassifier(n_estimators=100, random_state=42)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        logger.info(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        logger.info("Model training completed")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
        
        Returns:
            Predicted labels
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Input features
        
        Returns:
            Prediction probabilities
        """
        return self.model.predict_proba(X)
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> dict:
        """
        Perform cross-validation
        
        Args:
            X: Input features
            y: Labels
            cv: Number of CV folds
        
        Returns:
            Cross-validation scores
        """
        logger.info(f"Performing {cv}-fold cross-validation...")
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        
        result = {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'all_scores': scores
        }
        
        logger.info(f"Cross-validation scores: {result['mean_score']:.4f} (+/- {result['std_score']:.4f})")
        return result
    
    def feature_importance(self):
        """
        Get feature importances (for tree-based models)
        
        Returns:
            Feature importances if available
        """
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_)[0]
        else:
            logger.warning(f"{self.model_type} does not support feature importance")
            return None
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Perform hyperparameter tuning with GridSearchCV
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        if self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 15, 20],
                'min_samples_split': [5, 10],
            }
        
        elif self.model_type == 'gradient_boosting':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
            }
        
        else:
            logger.warning(f"Hyperparameter tuning not implemented for {self.model_type}")
            return
        
        logger.info("Starting hyperparameter tuning...")
        grid_search = GridSearchCV(self.model, param_grid, cv=5, n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

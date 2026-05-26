"""Feature engineering for Valorant match prediction"""

import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Create and engineer features for model training"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def create_features(self, matches: pd.DataFrame, player_stats: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from raw match and player data
        
        Args:
            matches: DataFrame with match information
            player_stats: DataFrame with player statistics
        
        Returns:
            DataFrame with engineered features
        """
        try:
            features = matches.copy()
            
            # Team performance features
            features = self._add_team_features(features, player_stats)
            
            # Player composition features
            features = self._add_player_composition_features(features)
            
            # Historical features
            features = self._add_historical_features(features)
            
            # Map features
            features = self._add_map_features(features)
            
            # Aggregate features
            features = self._add_aggregate_features(features)
            
            logger.info(f"Created {len(features.columns)} features")
            return features
        
        except Exception as e:
            logger.error(f"Error creating features: {e}")
            return pd.DataFrame()
    
    def _add_team_features(self, df: pd.DataFrame, player_stats: pd.DataFrame) -> pd.DataFrame:
        """
        Add team-level features
        
        Args:
            df: Features DataFrame
            player_stats: Player statistics
        
        Returns:
            Updated DataFrame
        """
        # Team average stats
        df['team1_avg_rating'] = 1.0  # Placeholder
        df['team2_avg_rating'] = 1.0  # Placeholder
        df['team1_avg_kd'] = 1.0      # Placeholder
        df['team2_avg_kd'] = 1.0      # Placeholder
        
        return df
    
    def _add_player_composition_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add features based on player composition and roles
        
        Args:
            df: Features DataFrame
        
        Returns:
            Updated DataFrame
        """
        # Agent diversity
        df['team1_agent_diversity'] = 0.5  # Placeholder
        df['team2_agent_diversity'] = 0.5  # Placeholder
        
        # Role distribution
        df['team1_controller_count'] = 1    # Placeholder
        df['team2_controller_count'] = 1    # Placeholder
        
        return df
    
    def _add_historical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add historical performance features
        
        Args:
            df: Features DataFrame
        
        Returns:
            Updated DataFrame
        """
        # Win rate
        df['team1_recent_win_rate'] = 0.5   # Placeholder
        df['team2_recent_win_rate'] = 0.5   # Placeholder
        
        # Head-to-head
        df['h2h_wins_team1'] = 0             # Placeholder
        df['h2h_wins_team2'] = 0             # Placeholder
        
        # Streak
        df['team1_win_streak'] = 0           # Placeholder
        df['team2_win_streak'] = 0           # Placeholder
        
        return df
    
    def _add_map_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add map-specific features
        
        Args:
            df: Features DataFrame
        
        Returns:
            Updated DataFrame
        """
        # Map win rates
        df['team1_map_win_rate'] = 0.5      # Placeholder
        df['team2_map_win_rate'] = 0.5      # Placeholder
        
        # Map experience
        df['team1_map_matches'] = 10        # Placeholder
        df['team2_map_matches'] = 10        # Placeholder
        
        return df
    
    def _add_aggregate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add aggregate features
        
        Args:
            df: Features DataFrame
        
        Returns:
            Updated DataFrame
        """
        # Rating difference
        if 'team1_avg_rating' in df.columns and 'team2_avg_rating' in df.columns:
            df['rating_difference'] = df['team1_avg_rating'] - df['team2_avg_rating']
        
        # Win rate difference
        if 'team1_recent_win_rate' in df.columns and 'team2_recent_win_rate' in df.columns:
            df['win_rate_difference'] = df['team1_recent_win_rate'] - df['team2_recent_win_rate']
        
        return df
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """
        Scale features using StandardScaler
        
        Args:
            X: Feature DataFrame
            fit: Whether to fit the scaler
        
        Returns:
            Scaled feature array
        """
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)
    
    def encode_categorical(self, df: pd.DataFrame, categorical_cols: List[str], fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features
        
        Args:
            df: DataFrame with categorical features
            categorical_cols: List of categorical column names
            fit: Whether to fit the encoders
        
        Returns:
            DataFrame with encoded features
        """
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col not in self.label_encoders and fit:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df[col])
            elif col in self.label_encoders:
                df_encoded[col] = self.label_encoders[col].transform(df[col])
        
        return df_encoded

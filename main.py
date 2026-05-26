#!/usr/bin/env python
"""Main entry point for Valorant predictor"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging

from src.scraper.vlr_scraper import VLRScraper
from src.scraper.liquipedia_scraper import LiquipediaScraper
from src.preprocessing.feature_engineering import FeatureEngineer
from src.training.train import train_sklearn, train_tensorflow, train_pytorch, prepare_data
from src.evaluation.metrics import ModelEvaluator
from src.prediction.predictor import Predictor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def scrape_data():
    """
    Scrape data from VLR.gg and Liquipedia
    """
    logger.info("Starting data scraping...")
    
    # Scrape from VLR.gg
    vlr_scraper = VLRScraper()
    logger.info("Scraping VLR.gg matches...")
    matches = vlr_scraper.get_matches(limit=100)
    
    # Scrape from Liquipedia
    liquipedia_scraper = LiquipediaScraper()
    logger.info("Scraping Liquipedia player stats...")
    player_stats = liquipedia_scraper.get_player_stats()
    
    if not matches:
        logger.error("No matches scraped")
        return None, None
    
    return pd.DataFrame(matches), player_stats

def train_models(X, y):
    """
    Train all models
    
    Args:
        X: Features
        y: Labels
    """
    logger.info("Training models...")
    
    models = {}
    
    # Train scikit-learn models
    logger.info("\n=== Training Scikit-learn Models ===")
    models['sklearn_rf'] = train_sklearn(X, y, model_type='random_forest')
    models['sklearn_gb'] = train_sklearn(X, y, model_type='gradient_boosting')
    models['sklearn_ensemble'] = train_sklearn(X, y, model_type='ensemble')
    
    # Train TensorFlow model
    logger.info("\n=== Training TensorFlow Model ===")
    models['tensorflow'] = train_tensorflow(X, y, epochs=50)
    
    # Train PyTorch model
    logger.info("\n=== Training PyTorch Model ===")
    models['pytorch'] = train_pytorch(X, y, epochs=50)
    
    return models

def main():
    """
    Main pipeline
    """
    parser = argparse.ArgumentParser(description='Valorant Win/Loss Predictor')
    parser.add_argument('--scrape', action='store_true', help='Scrape fresh data')
    parser.add_argument('--train', action='store_true', help='Train models')
    parser.add_argument('--predict', type=str, help='Make prediction on match data')
    
    args = parser.parse_args()
    
    # Create data directory
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    if args.scrape:
        matches_df, player_stats_df = scrape_data()
        if matches_df is not None:
            matches_df.to_csv('data/raw/matches.csv', index=False)
            if not player_stats_df.empty:
                player_stats_df.to_csv('data/raw/player_stats.csv', index=False)
            logger.info("Data saved to data/raw/")
    
    if args.train:
        # Load sample data (in production, this would be real scraped data)
        logger.info("Creating sample training data...")
        n_samples = 500
        X = pd.DataFrame({
            f'feature_{i}': np.random.randn(n_samples) for i in range(20)
        })
        y = pd.Series(np.random.randint(0, 2, n_samples), name='label')
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        
        # Train models
        models = train_models(X, y)
        
        logger.info("\n=== All models trained successfully ===")
    
    if args.predict:
        logger.info(f"Making prediction for: {args.predict}")
        # Load model and make prediction
        # This is a placeholder for actual prediction
        logger.info("Prediction functionality would be implemented here")
    
    if not args.scrape and not args.train and not args.predict:
        logger.info("Usage: python main.py --scrape | --train | --predict")

if __name__ == '__main__':
    main()

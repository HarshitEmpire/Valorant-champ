# Valorant Win/Loss Predictor

A machine learning model to predict Valorant match outcomes (win/loss) using data from VLR.gg and Liquipedia.

## Features

- **Data Collection**: Web scraping from VLR.gg and Liquipedia
- **Feature Engineering**: Team composition, player stats, historical performance, map data
- **ML Models**: scikit-learn, TensorFlow, and PyTorch implementations
- **Evaluation**: Accuracy, Precision, Recall, ROC-AUC metrics
- **Prediction**: Win/loss predictions for new matches

## Project Structure

```
.
├── README.md
├── requirements.txt
├── setup.py
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── __init__.py
│   ├── scraper/
│   │   ├── __init__.py
│   │   ├── vlr_scraper.py
│   │   └── liquipedia_scraper.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── sklearn_model.py
│   │   ├── tensorflow_model.py
│   │   └── pytorch_model.py
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py
│   └── prediction/
│       ├── __init__.py
│       └── predictor.py
├── notebooks/
│   └── exploratory_analysis.ipynb
└── tests/
    └── test_models.py
```

## Installation

```bash
# Clone the repository
git clone https://github.com/HarshitEmpire/Valorant-champ.git
cd Valorant-champ

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Data Collection

```python
from src.scraper.vlr_scraper import VLRScraper
from src.scraper.liquipedia_scraper import LiquipediaScraper

# Scrape match data
vlr_scraper = VLRScraper()
matches = vlr_scraper.get_matches(limit=1000)

liquipedia_scraper = LiquipediaScraper()
player_stats = liquipedia_scraper.get_player_stats()
```

### 2. Feature Engineering

```python
from src.preprocessing.feature_engineering import FeatureEngineer

feature_engineer = FeatureEngineer()
features = feature_engineer.create_features(matches, player_stats)
```

### 3. Train Models

```python
from src.training.train import train_sklearn, train_tensorflow, train_pytorch

# Train scikit-learn model
sklearn_model = train_sklearn(features)

# Train TensorFlow model
tf_model = train_tensorflow(features)

# Train PyTorch model
pytorch_model = train_pytorch(features)
```

### 4. Make Predictions

```python
from src.prediction.predictor import Predictor

predictor = Predictor(model=sklearn_model)
prediction = predictor.predict(match_data)
print(f"Win Probability: {prediction['win_probability']:.2%}")
```

## Data Sources

- **VLR.gg**: https://www.vlr.gg/ - Professional Valorant match statistics
- **Liquipedia**: https://liquipedia.net/valorant/Main_Page - Team and player information

## Model Performance

Metrics will be updated as models are trained:

| Model | Accuracy | Precision | Recall | ROC-AUC |
|-------|----------|-----------|--------|----------|
| Scikit-learn | TBD | TBD | TBD | TBD |
| TensorFlow | TBD | TBD | TBD | TBD |
| PyTorch | TBD | TBD | TBD | TBD |

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - see LICENSE file for details

## Contact

For questions or suggestions, reach out to [@HarshitEmpire](https://github.com/HarshitEmpire)

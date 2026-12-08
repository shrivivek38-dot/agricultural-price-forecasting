from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
MODEL_FOLD = 7
MODEL_NAMES = ('CatBoost', 'XGBoost', 'LightGBM')
SPIKE_7D_THRESHOLD = 0.10
SPIKE_30D_THRESHOLD = 0.20

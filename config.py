from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEMO_DATA = DATA_DIR / "demo" / "supply_chain_demo.csv"
RAW_DATA = DATA_DIR / "raw" / "DataCoSupplyChainDataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "delivery_risk_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_STATE = 42

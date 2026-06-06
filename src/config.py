import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RECOMMENDATIONS_DIR = OUTPUTS_DIR / "recommendations"

for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, CACHE_DIR, METRICS_DIR, MODELS_DIR, FIGURES_DIR, RECOMMENDATIONS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

def load_config():
    config_path = PROJECT_ROOT / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def get_github_token():
    token = os.getenv("GITHUB_TOKEN")
    if not token or token == "your_github_token_here":
        raise ValueError(
            "GitHub token not found or not configured.\n"
            "Please create a .env file in the project root with:\n"
            "GITHUB_TOKEN=your_actual_github_token\n"
            "You can create a token at: https://github.com/settings/tokens"
        )
    return token

CONFIG = load_config()

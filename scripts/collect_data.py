import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging
from src.data_collection import collect_data

if __name__ == "__main__":
    setup_logging()
    collect_data()

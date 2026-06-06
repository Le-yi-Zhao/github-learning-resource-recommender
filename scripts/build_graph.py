import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging, log_step
from src.preprocessing import preprocess_data
from src.weak_labeling import generate_weak_labels
from src.feature_engineering import engineer_features
from src.graph_builder import build_learning_graph

if __name__ == "__main__":
    setup_logging()

    log_step("Data Preprocessing")
    preprocess_data()

    log_step("Weak Label Generation")
    generate_weak_labels()

    log_step("Feature Engineering")
    engineer_features()

    log_step("Graph Construction")
    build_learning_graph()

    print("\nGraph building completed successfully!")

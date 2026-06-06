import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging
from src.dataset import load_graph_data, create_train_val_test_masks
from src.train_gnn import train_gnn

if __name__ == "__main__":
    setup_logging()

    graph_data = load_graph_data()
    graph_data = create_train_val_test_masks(graph_data)

    train_gnn(graph_data)

    print("\nTraining completed successfully!")

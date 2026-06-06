import torch
import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import train_test_split
from src.config import PROCESSED_DATA_DIR, CONFIG

logger = logging.getLogger(__name__)

def load_repository_dataframe():
    df_path = PROCESSED_DATA_DIR / "labeled_repositories.csv"
    df = pd.read_csv(df_path)
    return df

def load_graph_data():
    graph_path = PROCESSED_DATA_DIR / "graph_data.pt"
    graph_data = torch.load(graph_path)
    return graph_data

def load_node_mapping():
    from src.utils import load_json
    node_mapping = load_json(PROCESSED_DATA_DIR / "node_mapping.json")
    return node_mapping

def create_train_val_test_masks(graph_data, seed=None):
    logger.info("[Dataset] Creating train/val/test masks")

    if seed is None:
        seed = CONFIG['training']['seed']

    train_ratio = CONFIG['training']['train_ratio']
    val_ratio = CONFIG['training']['val_ratio']
    test_ratio = CONFIG['training']['test_ratio']

    repo_mask = graph_data['repo_node_mask']
    y = graph_data['y']

    repo_indices = torch.where(repo_mask)[0].numpy()
    repo_labels = y[repo_mask].numpy()

    train_idx, temp_idx, train_labels, temp_labels = train_test_split(
        repo_indices, repo_labels,
        train_size=train_ratio,
        stratify=repo_labels,
        random_state=seed
    )

    val_size = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_size,
        stratify=temp_labels,
        random_state=seed
    )

    n_nodes = graph_data['x'].shape[0]
    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    graph_data['train_mask'] = train_mask
    graph_data['val_mask'] = val_mask
    graph_data['test_mask'] = test_mask

    logger.info(f"[Dataset] Train: {train_mask.sum().item()}, Val: {val_mask.sum().item()}, Test: {test_mask.sum().item()}")

    return graph_data

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()

    df = load_repository_dataframe()
    logger.info(f"Loaded {len(df)} repositories")

    graph_data = load_graph_data()
    logger.info(f"Loaded graph with {graph_data['x'].shape[0]} nodes")

    graph_data = create_train_val_test_masks(graph_data)
    logger.info("Created train/val/test masks")

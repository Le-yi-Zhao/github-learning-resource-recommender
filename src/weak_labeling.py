import pandas as pd
import logging
from collections import Counter
from src.config import PROCESSED_DATA_DIR, METRICS_DIR, CONFIG
from src.utils import save_json

logger = logging.getLogger(__name__)

WEAK_LABEL_KEYWORDS = {
    "Data Structures": [
        "data structure",
        "data structures",
        "data-structure",
        "linked list",
        "linkedlist",
        "stack",
        "queue",
        "deque",
        "tree",
        "binary tree",
        "binary search tree",
        "bst",
        "heap",
        "priority queue",
        "hash table",
        "hashmap",
        "hashtable",
        "hash map",
        "graph structure",
        "trie",
        "prefix tree",
        "avl tree",
        "red-black tree",
        "b-tree",
        "array",
        "list implementation",
        "set implementation",
        "map implementation"
    ],
    "Algorithms": [
        "algorithm",
        "algorithms",
        "algo",
        "sorting",
        "sort",
        "searching",
        "search",
        "dynamic programming",
        "dp",
        "greedy",
        "recursion",
        "recursive",
        "backtracking",
        "divide and conquer",
        "graph algorithm",
        "shortest path",
        "dijkstra",
        "bellman-ford",
        "floyd-warshall",
        "leetcode",
        "coding interview",
        "competitive programming",
        "algorithmic",
        "time complexity",
        "space complexity",
        "big o"
    ],
    "Machine Learning": [
        "machine learning",
        "deep learning",
        "neural network",
        "classification",
        "regression",
        "clustering",
        "pytorch",
        "tensorflow",
        "scikit-learn",
        "sklearn",
        "supervised learning",
        "unsupervised learning",
        "reinforcement learning",
        "ml",
        "ai",
        "artificial intelligence",
        "cnn",
        "rnn",
        "lstm",
        "transformer",
        "bert",
        "gpt",
        "model training",
        "feature engineering",
        "data science"
    ]
}

def score_repository(row, label):
    keywords = WEAK_LABEL_KEYWORDS[label]
    score = 0

    topics = row['topics'] if isinstance(row['topics'], list) else []
    topics_text = ' '.join(topics).lower()
    for keyword in keywords:
        if keyword in topics_text:
            score += 3

    description = str(row['description']).lower()
    for keyword in keywords:
        if keyword in description:
            score += 2

    readme = str(row['readme_text']).lower()
    for keyword in keywords:
        if keyword in readme:
            score += 1

    search_keyword = str(row['search_keyword']).lower()
    for keyword in keywords:
        if keyword in search_keyword:
            score += 2
            break

    initial_category = str(row['initial_category'])
    if initial_category == label:
        score += 2

    return score

def assign_weak_labels(df):
    logger.info("[Weak Labeling] Starting weak label generation")

    labels = CONFIG['labels']
    weak_labels = []
    weak_label_scores = []

    for idx, row in df.iterrows():
        scores = {}
        for label in labels:
            scores[label] = score_repository(row, label)

        max_score = max(scores.values())
        best_label = max(scores, key=scores.get)

        if max_score < 3:
            weak_labels.append('unknown')
        else:
            weak_labels.append(best_label)

        weak_label_scores.append(max_score)

    df['weak_label'] = weak_labels
    df['weak_label_score'] = weak_label_scores

    df_labeled = df[df['weak_label'] != 'unknown'].copy()
    logger.info(f"[Weak Labeling] Assigned labels for {len(df_labeled)} repositories")
    logger.info(f"[Weak Labeling] Excluded {len(df) - len(df_labeled)} repositories with unknown labels")

    label_counts = Counter(df_labeled['weak_label'])
    logger.info(f"[Weak Labeling] Label distribution: {dict(label_counts)}")

    max_per_label = max(label_counts.values())
    balanced_dfs = []

    for label in labels:
        label_df = df_labeled[df_labeled['weak_label'] == label].copy()
        if len(label_df) > max_per_label * 0.7:
            label_df = label_df.nlargest(int(max_per_label * 1.2), 'weak_label_score')
        balanced_dfs.append(label_df)

    df_balanced = pd.concat(balanced_dfs, ignore_index=True)
    logger.info(f"[Weak Labeling] After balancing: {len(df_balanced)} repositories")

    final_label_counts = Counter(df_balanced['weak_label'])
    logger.info(f"[Weak Labeling] Final label distribution: {dict(final_label_counts)}")

    output_path = PROCESSED_DATA_DIR / "labeled_repositories.csv"
    df_balanced.to_csv(output_path, index=False)
    logger.info(f"[Weak Labeling] Saved labeled data to {output_path}")

    label_dist = {
        'total': len(df_balanced),
        'distribution': dict(final_label_counts)
    }
    save_json(label_dist, METRICS_DIR / "label_distribution.json")

    return df_balanced

def generate_weak_labels():
    input_path = PROCESSED_DATA_DIR / "repositories_clean.csv"
    df = pd.read_csv(input_path)

    df['topics'] = df['topics'].apply(lambda x: eval(x) if isinstance(x, str) and x.startswith('[') else [])

    df_labeled = assign_weak_labels(df)
    return df_labeled

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    generate_weak_labels()

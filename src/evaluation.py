import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from src.config import METRICS_DIR, FIGURES_DIR, PROCESSED_DATA_DIR
from src.recommender import GNNRecommender
from src.baselines import KeywordMatchingBaseline, TFIDFSimilarityBaseline
from src.utils import save_json, load_json

logger = logging.getLogger(__name__)

EVAL_QUERIES = {
    "Data Structures": [
        "binary tree",
        "linked list",
        "hash table",
        "stack queue"
    ],
    "Algorithms": [
        "sorting algorithms",
        "dynamic programming",
        "graph algorithms",
        "recursion"
    ],
    "Machine Learning": [
        "machine learning",
        "neural network",
        "classification",
        "deep learning"
    ]
}

def precision_at_k(recommendations, query_category, k):
    top_k = recommendations.head(k)
    relevant = top_k[top_k['weak_label'] == query_category]
    return len(relevant) / k if k > 0 else 0

def recall_at_k(recommendations, query_category, k, total_relevant):
    top_k = recommendations.head(k)
    relevant = top_k[top_k['weak_label'] == query_category]
    return len(relevant) / total_relevant if total_relevant > 0 else 0

def evaluate_recommendations():
    logger.info("[Evaluation] Starting recommendation evaluation")

    df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_repositories.csv")

    recommender = GNNRecommender()
    keyword_baseline = KeywordMatchingBaseline(df)
    tfidf_baseline = TFIDFSimilarityBaseline(df)

    methods = {
        'keyword': keyword_baseline,
        'tfidf': tfidf_baseline,
        'gnn': recommender
    }

    results = {method: {'precision@5': [], 'precision@10': [], 'recall@5': [], 'recall@10': []}
               for method in methods}

    for category, queries in EVAL_QUERIES.items():
        total_relevant = len(df[df['weak_label'] == category])

        for query in queries:
            for method_name, method_obj in methods.items():
                if method_name == 'gnn':
                    recs = method_obj.recommend_gnn(query, top_k=10)
                else:
                    recs = method_obj.recommend(query, top_k=10)

                p5 = precision_at_k(recs, category, 5)
                p10 = precision_at_k(recs, category, 10)
                r5 = recall_at_k(recs, category, 5, total_relevant)
                r10 = recall_at_k(recs, category, 10, total_relevant)

                results[method_name]['precision@5'].append(p5)
                results[method_name]['precision@10'].append(p10)
                results[method_name]['recall@5'].append(r5)
                results[method_name]['recall@10'].append(r10)

    recommendation_metrics = {}
    for method_name, metrics in results.items():
        recommendation_metrics[method_name] = {
            'precision@5': float(np.mean(metrics['precision@5'])),
            'precision@10': float(np.mean(metrics['precision@10'])),
            'recall@5': float(np.mean(metrics['recall@5'])),
            'recall@10': float(np.mean(metrics['recall@10'])),
            'mean_precision@k': float(np.mean(metrics['precision@5'] + metrics['precision@10']))
        }

    save_json(recommendation_metrics, METRICS_DIR / "recommendation_metrics.json")
    logger.info(f"[Evaluation] Saved recommendation metrics")

    for method, metrics in recommendation_metrics.items():
        logger.info(f"[Evaluation] {method}: P@5={metrics['precision@5']:.4f}, P@10={metrics['precision@10']:.4f}")

    return recommendation_metrics

def plot_confusion_matrix():
    logger.info("[Evaluation] Plotting confusion matrix")

    classification_metrics = load_json(METRICS_DIR / "classification_metrics.json")
    cm = np.array(classification_metrics['confusion_matrix'])
    labels = list(classification_metrics['per_class_metrics'].keys())

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix - GraphSAGE Classification')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    output_path = FIGURES_DIR / "confusion_matrix.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    logger.info(f"[Evaluation] Saved confusion matrix to {output_path}")

def evaluate_all():
    recommendation_metrics = evaluate_recommendations()
    plot_confusion_matrix()

    logger.info("[Evaluation] Evaluation completed")

    return recommendation_metrics

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    evaluate_all()

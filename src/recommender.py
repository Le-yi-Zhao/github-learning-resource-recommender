import torch
import pandas as pd
import numpy as np
import logging
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from src.model import GraphSAGEClassifier
from src.config import CONFIG, PROCESSED_DATA_DIR, MODELS_DIR, RECOMMENDATIONS_DIR
from src.dataset import load_graph_data
from src.baselines import KeywordMatchingBaseline, TFIDFSimilarityBaseline
from src.utils import load_json

logger = logging.getLogger(__name__)

class GNNRecommender:
    def __init__(self):
        self.df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_repositories.csv")
        self.graph_data = load_graph_data()
        self.node_mapping = load_json(PROCESSED_DATA_DIR / "node_mapping.json")
        self.vectorizer = joblib.load(PROCESSED_DATA_DIR / "tfidf_vectorizer.pkl")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        input_dim = self.graph_data['x'].shape[1]
        hidden_dim = CONFIG['training']['hidden_dim']
        num_classes = self.graph_data['num_classes']
        num_layers = CONFIG['training']['num_layers']
        dropout = CONFIG['training']['dropout']

        self.model = GraphSAGEClassifier(input_dim, hidden_dim, num_classes, num_layers, dropout)
        self.model.load_state_dict(torch.load(MODELS_DIR / "graphsage.pt", map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()

        with torch.no_grad():
            x = self.graph_data['x'].to(self.device)
            edge_index = self.graph_data['edge_index'].to(self.device)
            self.embeddings = self.model.get_embeddings(x, edge_index).cpu().numpy()
            self.predictions = self.model(x, edge_index).softmax(dim=1).cpu().numpy()

        self.repo_indices = []
        for idx, row in self.df.iterrows():
            node_id = f"repo_{row['repo_id']}"
            if node_id in self.node_mapping:
                node_idx = self.node_mapping[node_id]
                self.repo_indices.append(node_idx)
            else:
                self.repo_indices.append(-1)

        self.keyword_baseline = KeywordMatchingBaseline(self.df)
        self.tfidf_baseline = TFIDFSimilarityBaseline(self.df)

    def recommend_gnn(self, query, top_k=10):
        query_vec = self.vectorizer.transform([query.lower()])
        tfidf_matrix = self.vectorizer.transform(self.df['combined_text'])
        text_similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

        gnn_weight = CONFIG['recommendation']['gnn_weight']
        text_weight = CONFIG['recommendation']['text_weight']
        metadata_weight = CONFIG['recommendation']['metadata_weight']

        scores = []
        for idx, row in self.df.iterrows():
            node_idx = self.repo_indices[idx]
            if node_idx == -1:
                scores.append(0)
                continue

            gnn_embedding = self.embeddings[node_idx]
            gnn_pred = self.predictions[node_idx]
            gnn_score = np.max(gnn_pred)

            text_sim = text_similarities[idx]

            stars_normalized = np.log1p(row['stars']) / 10.0
            metadata_score = min(stars_normalized, 1.0)

            final_score = (gnn_weight * gnn_score +
                          text_weight * text_sim +
                          metadata_weight * metadata_score)

            scores.append(final_score)

        self.df['score'] = scores
        self.df['predicted_label'] = [self.graph_data['label_encoder'][np.argmax(self.predictions[idx])]
                                       if idx != -1 else 'unknown'
                                       for idx in self.repo_indices]

        recommendations = self.df.nlargest(top_k, 'score')

        return recommendations[['full_name', 'description', 'weak_label', 'predicted_label',
                               'stars', 'language', 'topics', 'html_url', 'score']]

    def recommend(self, query, top_k=10, method='gnn'):
        if method == 'gnn':
            return self.recommend_gnn(query, top_k)
        elif method == 'tfidf':
            return self.tfidf_baseline.recommend(query, top_k)
        elif method == 'keyword':
            return self.keyword_baseline.recommend(query, top_k)
        else:
            raise ValueError(f"Unknown method: {method}")

def generate_gnn_recommendations():
    logger.info("[Recommender] Generating GNN recommendation examples")

    recommender = GNNRecommender()

    test_queries = [
        "binary tree",
        "sorting algorithms",
        "machine learning"
    ]

    gnn_results = []

    for query in test_queries:
        logger.info(f"[Recommender] Testing query: '{query}'")
        recs = recommender.recommend_gnn(query, top_k=10)
        recs['query'] = query
        recs['method'] = 'gnn'
        gnn_results.append(recs)

    gnn_df = pd.concat(gnn_results, ignore_index=True)
    gnn_df.to_csv(RECOMMENDATIONS_DIR / "gnn_recommendation_examples.csv", index=False)

    logger.info(f"[Recommender] Saved GNN recommendation examples")

    return recommender

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    generate_gnn_recommendations()

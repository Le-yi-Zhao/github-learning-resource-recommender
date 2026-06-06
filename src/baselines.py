import pandas as pd
import numpy as np
import logging
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from src.config import PROCESSED_DATA_DIR, RECOMMENDATIONS_DIR
from src.utils import load_json

logger = logging.getLogger(__name__)

class KeywordMatchingBaseline:
    def __init__(self, df):
        self.df = df

    def recommend(self, query, top_k=10):
        query = query.lower()
        scores = []

        for idx, row in self.df.iterrows():
            score = 0

            topics = row['topics']
            if isinstance(topics, str):
                topics = eval(topics) if topics.startswith('[') else []
            topics_text = ' '.join(topics).lower()
            if query in topics_text:
                score += 3

            description = str(row['description']).lower()
            if query in description:
                score += 2

            readme = str(row['readme_text']).lower()
            if query in readme:
                score += 1

            weak_label = str(row['weak_label']).lower()
            if query in weak_label:
                score += 2

            scores.append(score)

        self.df['score'] = scores
        recommendations = self.df.nlargest(top_k, 'score')

        return recommendations[['full_name', 'description', 'weak_label', 'stars', 'language', 'topics', 'html_url', 'score']]

class TFIDFSimilarityBaseline:
    def __init__(self, df):
        self.df = df
        self.vectorizer = joblib.load(PROCESSED_DATA_DIR / "tfidf_vectorizer.pkl")
        self.tfidf_matrix = self.vectorizer.transform(df['combined_text'])

    def recommend(self, query, top_k=10):
        query_vec = self.vectorizer.transform([query.lower()])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        self.df['score'] = similarities
        recommendations = self.df.nlargest(top_k, 'score')

        return recommendations[['full_name', 'description', 'weak_label', 'stars', 'language', 'topics', 'html_url', 'score']]

def run_baselines():
    logger.info("[Baselines] Running baseline methods")

    df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_repositories.csv")

    keyword_baseline = KeywordMatchingBaseline(df)
    tfidf_baseline = TFIDFSimilarityBaseline(df)

    test_queries = [
        "binary tree",
        "sorting algorithms",
        "machine learning"
    ]

    keyword_results = []
    tfidf_results = []

    for query in test_queries:
        logger.info(f"[Baselines] Testing query: '{query}'")

        kw_recs = keyword_baseline.recommend(query, top_k=10)
        kw_recs['query'] = query
        kw_recs['method'] = 'keyword'
        keyword_results.append(kw_recs)

        tfidf_recs = tfidf_baseline.recommend(query, top_k=10)
        tfidf_recs['query'] = query
        tfidf_recs['method'] = 'tfidf'
        tfidf_results.append(tfidf_recs)

    keyword_df = pd.concat(keyword_results, ignore_index=True)
    tfidf_df = pd.concat(tfidf_results, ignore_index=True)

    keyword_df.to_csv(RECOMMENDATIONS_DIR / "keyword_baseline_examples.csv", index=False)
    tfidf_df.to_csv(RECOMMENDATIONS_DIR / "tfidf_baseline_examples.csv", index=False)

    logger.info(f"[Baselines] Saved keyword baseline examples")
    logger.info(f"[Baselines] Saved TF-IDF baseline examples")

    return keyword_baseline, tfidf_baseline

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    run_baselines()

import pandas as pd
import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
import joblib
from datetime import datetime
from src.config import PROCESSED_DATA_DIR, CONFIG
from src.utils import save_json

logger = logging.getLogger(__name__)

def extract_features(df):
    logger.info("[Feature Engineering] Starting feature extraction")

    tfidf_max_features = CONFIG['features']['tfidf_max_features']
    min_readme_length = CONFIG['features']['min_readme_length']

    df = df[df['combined_text'].str.len() >= min_readme_length].copy()
    logger.info(f"[Feature Engineering] Repositories with sufficient text: {len(df)}")

    logger.info("[Feature Engineering] Extracting TF-IDF features")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2
    )
    tfidf_features = tfidf_vectorizer.fit_transform(df['combined_text'])
    logger.info(f"[Feature Engineering] TF-IDF shape: {tfidf_features.shape}")

    logger.info("[Feature Engineering] Extracting topics features")
    topics_list = df['topics'].apply(lambda x: eval(x) if isinstance(x, str) and x.startswith('[') else (x if isinstance(x, list) else []))
    mlb_topics = MultiLabelBinarizer()
    topics_features = mlb_topics.fit_transform(topics_list)
    logger.info(f"[Feature Engineering] Topics features shape: {topics_features.shape}")

    logger.info("[Feature Engineering] Extracting language features")
    le_language = LabelEncoder()
    df['language_encoded'] = le_language.fit_transform(df['language'].fillna('unknown'))
    n_languages = len(le_language.classes_)
    language_features = np.zeros((len(df), n_languages))
    language_features[np.arange(len(df)), df['language_encoded']] = 1
    logger.info(f"[Feature Engineering] Language features shape: {language_features.shape}")

    logger.info("[Feature Engineering] Extracting metadata features")
    stars_log = np.log1p(df['stars'].values).reshape(-1, 1)
    forks_log = np.log1p(df['forks'].values).reshape(-1, 1)
    watchers_log = np.log1p(df['watchers'].values).reshape(-1, 1)

    current_date = pd.Timestamp.now(tz='UTC')
    df['updated_at'] = pd.to_datetime(df['updated_at'], errors='coerce', utc=True)
    df['days_since_update'] = (current_date - df['updated_at']).dt.days
    df['days_since_update'] = df['days_since_update'].fillna(df['days_since_update'].median())
    recency = (1 / (1 + df['days_since_update'].values / 365)).reshape(-1, 1)

    readme_length = np.log1p(df['readme_text'].str.len().values).reshape(-1, 1)

    metadata_features = np.hstack([stars_log, forks_log, watchers_log, recency, readme_length])
    logger.info(f"[Feature Engineering] Metadata features shape: {metadata_features.shape}")

    logger.info("[Feature Engineering] Combining all features")
    all_features = np.hstack([
        tfidf_features.toarray(),
        topics_features,
        language_features,
        metadata_features
    ])

    # Handle any NaN or Inf values
    all_features = np.nan_to_num(all_features, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info(f"[Feature Engineering] Final feature shape: {all_features.shape}")

    output_features = PROCESSED_DATA_DIR / "repo_features.npz"
    np.savez_compressed(output_features, features=all_features, repo_ids=df['repo_id'].values)
    logger.info(f"[Feature Engineering] Saved features to {output_features}")

    feature_metadata = {
        'total_features': all_features.shape[1],
        'tfidf_features': tfidf_features.shape[1],
        'topics_features': topics_features.shape[1],
        'language_features': language_features.shape[1],
        'metadata_features': metadata_features.shape[1],
        'n_repositories': len(df)
    }
    save_json(feature_metadata, PROCESSED_DATA_DIR / "feature_metadata.json")

    joblib.dump(tfidf_vectorizer, PROCESSED_DATA_DIR / "tfidf_vectorizer.pkl")
    logger.info("[Feature Engineering] Saved TF-IDF vectorizer")

    return all_features, df

def engineer_features():
    input_path = PROCESSED_DATA_DIR / "labeled_repositories.csv"
    df = pd.read_csv(input_path)

    features, df_filtered = extract_features(df)

    df_filtered.to_csv(PROCESSED_DATA_DIR / "labeled_repositories.csv", index=False)

    return features, df_filtered

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    engineer_features()

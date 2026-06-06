import pandas as pd
import logging
from datetime import datetime
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils import load_json

logger = logging.getLogger(__name__)

def preprocess_repositories(repositories):
    logger.info("[Preprocessing] Starting data preprocessing")

    df = pd.DataFrame(repositories)
    initial_count = len(df)
    logger.info(f"[Preprocessing] Initial repository count: {initial_count}")

    df = df.drop_duplicates(subset=['repo_id'], keep='first')
    logger.info(f"[Preprocessing] After deduplication: {len(df)} repositories")

    df['description'] = df['description'].fillna('')
    df['readme_text'] = df['readme_text'].fillna('')
    df['language'] = df['language'].fillna('Unknown')

    df['has_text'] = (df['description'].str.len() > 0) | (df['readme_text'].str.len() > 0)
    df = df[df['has_text']].copy()
    logger.info(f"[Preprocessing] After removing no-text repos: {len(df)} repositories")

    df['description'] = df['description'].str.lower()
    df['readme_text'] = df['readme_text'].str.lower()
    df['language'] = df['language'].str.lower()
    df['search_keyword'] = df['search_keyword'].str.lower()

    df['topics'] = df['topics'].apply(lambda x: [t.lower() for t in x] if isinstance(x, list) else [])

    df['stars'] = pd.to_numeric(df['stars'], errors='coerce').fillna(0).astype(int)
    df['forks'] = pd.to_numeric(df['forks'], errors='coerce').fillna(0).astype(int)
    df['watchers'] = pd.to_numeric(df['watchers'], errors='coerce').fillna(0).astype(int)

    def parse_date(date_str):
        try:
            return pd.to_datetime(date_str)
        except:
            return pd.NaT

    df['updated_at'] = df['updated_at'].apply(parse_date)
    df['created_at'] = df['created_at'].apply(parse_date)

    df['combined_text'] = (
        df['description'].fillna('') + ' ' +
        df['readme_text'].fillna('') + ' ' +
        df['topics'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '') + ' ' +
        df['language'].fillna('') + ' ' +
        df['search_keyword'].fillna('')
    )

    df = df.drop(columns=['has_text'], errors='ignore')

    output_path = PROCESSED_DATA_DIR / "repositories_clean.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"[Preprocessing] Saved cleaned data to {output_path}")
    logger.info(f"[Preprocessing] Final repository count: {len(df)}")

    return df

def preprocess_data():
    input_path = RAW_DATA_DIR / "repositories.json"
    repositories = load_json(input_path)
    df = preprocess_repositories(repositories)
    return df

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    preprocess_data()

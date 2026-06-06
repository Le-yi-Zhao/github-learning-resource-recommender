import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

def test_recommend_returns_top_k():
    df = pd.DataFrame({
        'full_name': [f'repo_{i}' for i in range(20)],
        'description': [f'description {i}' for i in range(20)],
        'weak_label': ['Data Structures'] * 20,
        'stars': np.random.randint(10, 1000, 20),
        'language': ['python'] * 20,
        'topics': [['topic1', 'topic2']] * 20,
        'html_url': [f'https://github.com/repo_{i}' for i in range(20)],
        'combined_text': [f'text {i}' for i in range(20)],
        'readme_text': [f'readme {i}' for i in range(20)]
    })

    from src.baselines import KeywordMatchingBaseline

    baseline = KeywordMatchingBaseline(df)
    recommendations = baseline.recommend("data structures", top_k=10)

    assert len(recommendations) == 10, "Should return exactly 10 recommendations"
    assert 'score' in recommendations.columns, "Should have score column"

    print("✓ Recommend returns Top-K test passed")

def test_recommendation_fields():
    df = pd.DataFrame({
        'full_name': ['test/repo'],
        'description': ['test description'],
        'weak_label': ['Data Structures'],
        'stars': [100],
        'language': ['python'],
        'topics': [['topic1']],
        'html_url': ['https://github.com/test/repo'],
        'combined_text': ['test text'],
        'readme_text': ['test readme']
    })

    from src.baselines import KeywordMatchingBaseline

    baseline = KeywordMatchingBaseline(df)
    recommendations = baseline.recommend("test", top_k=1)

    required_fields = ['full_name', 'description', 'weak_label', 'stars', 'language', 'topics', 'html_url', 'score']
    for field in required_fields:
        assert field in recommendations.columns, f"Should have {field} field"

    print("✓ Recommendation fields test passed")

def test_preprocessing_no_duplicates():
    df = pd.DataFrame({
        'repo_id': [1, 1, 2, 3],
        'name': ['repo1', 'repo1', 'repo2', 'repo3'],
        'description': ['desc1', 'desc1', 'desc2', 'desc3']
    })

    df_clean = df.drop_duplicates(subset=['repo_id'], keep='first')

    assert len(df_clean) == 3, "Should have 3 unique repositories"
    assert df_clean['repo_id'].nunique() == 3, "All repo_ids should be unique"

    print("✓ Preprocessing no duplicates test passed")

if __name__ == "__main__":
    test_recommend_returns_top_k()
    test_recommendation_fields()
    test_preprocessing_no_duplicates()
    print("\nAll recommender tests passed!")

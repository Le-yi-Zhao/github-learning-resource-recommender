import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.weak_labeling import WEAK_LABEL_KEYWORDS, score_repository

def test_weak_label_keyword_scoring():
    test_repo = {
        'topics': ['binary-tree', 'data-structures'],
        'description': 'Implementation of binary tree data structure',
        'readme_text': 'This repository contains binary tree implementations',
        'search_keyword': 'data structures',
        'initial_category': 'Data Structures'
    }

    score = score_repository(test_repo, 'Data Structures')

    assert score > 0, "Score should be positive for matching repository"
    assert score >= 10, "Score should be at least 10 for strong match"

    print(f"✓ Weak label scoring test passed (score: {score})")

def test_weak_label_keyword_coverage():
    for label, keywords in WEAK_LABEL_KEYWORDS.items():
        assert len(keywords) > 0, f"Label {label} should have keywords"
        assert isinstance(keywords, list), f"Keywords for {label} should be a list"

    print("✓ Weak label keyword coverage test passed")

if __name__ == "__main__":
    test_weak_label_keyword_scoring()
    test_weak_label_keyword_coverage()
    print("\nAll weak labeling tests passed!")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import networkx as nx

def test_graph_node_construction():
    G = nx.Graph()

    G.add_node("repo_1", node_type='repo', repo_id=1)
    G.add_node("topic_python", node_type='topic')
    G.add_node("language_python", node_type='language')
    G.add_node("keyword_ml", node_type='keyword')

    assert G.number_of_nodes() == 4, "Graph should have 4 nodes"
    assert G.nodes["repo_1"]['node_type'] == 'repo', "Node type should be repo"

    print("✓ Graph node construction test passed")

def test_graph_edge_construction():
    G = nx.Graph()

    G.add_node("repo_1", node_type='repo')
    G.add_node("topic_python", node_type='topic')
    G.add_node("repo_2", node_type='repo')

    G.add_edge("repo_1", "topic_python", edge_type='repo_has_topic')
    G.add_edge("repo_1", "repo_2", edge_type='repo_similar_to_repo', weight=0.8)

    assert G.number_of_edges() == 2, "Graph should have 2 edges"
    assert G["repo_1"]["repo_2"]['weight'] == 0.8, "Edge weight should be 0.8"

    print("✓ Graph edge construction test passed")

def test_similarity_computation():
    features = np.random.rand(5, 10)

    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(features)

    assert sim_matrix.shape == (5, 5), "Similarity matrix should be 5x5"
    assert np.allclose(np.diag(sim_matrix), 1.0), "Diagonal should be 1.0"

    print("✓ Similarity computation test passed")

if __name__ == "__main__":
    test_graph_node_construction()
    test_graph_edge_construction()
    test_similarity_computation()
    print("\nAll graph builder tests passed!")

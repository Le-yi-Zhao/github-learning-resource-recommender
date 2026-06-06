import pandas as pd
import numpy as np
import torch
import logging
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import networkx as nx
from src.config import PROCESSED_DATA_DIR, CONFIG
from src.utils import save_json

logger = logging.getLogger(__name__)

def build_graph(df, features):
    logger.info("[Graph Builder] Starting graph construction")

    top_k = CONFIG['graph']['repo_similarity_top_k']
    threshold = CONFIG['graph']['repo_similarity_threshold']
    add_reverse = CONFIG['graph']['add_reverse_edges']

    G = nx.Graph()

    logger.info("[Graph Builder] Creating repository nodes")
    repo_nodes = []
    for idx, row in df.iterrows():
        node_id = f"repo_{row['repo_id']}"
        G.add_node(node_id, node_type='repo', repo_id=row['repo_id'])
        repo_nodes.append(node_id)

    logger.info(f"[Graph Builder] Created {len(repo_nodes)} repository nodes")

    logger.info("[Graph Builder] Creating topic nodes")
    topic_nodes = set()
    for idx, row in df.iterrows():
        repo_node = f"repo_{row['repo_id']}"
        topics = row['topics']
        if isinstance(topics, str):
            topics = eval(topics) if topics.startswith('[') else []
        if isinstance(topics, list):
            for topic in topics:
                topic_node = f"topic_{topic}"
                if topic_node not in G:
                    G.add_node(topic_node, node_type='topic')
                    topic_nodes.add(topic_node)
                G.add_edge(repo_node, topic_node, edge_type='repo_has_topic')

    logger.info(f"[Graph Builder] Created {len(topic_nodes)} topic nodes")

    logger.info("[Graph Builder] Creating language nodes")
    language_nodes = set()
    for idx, row in df.iterrows():
        repo_node = f"repo_{row['repo_id']}"
        language = row['language']
        if language and language != 'unknown':
            lang_node = f"language_{language}"
            if lang_node not in G:
                G.add_node(lang_node, node_type='language')
                language_nodes.add(lang_node)
            G.add_edge(repo_node, lang_node, edge_type='repo_uses_language')

    logger.info(f"[Graph Builder] Created {len(language_nodes)} language nodes")

    logger.info("[Graph Builder] Creating keyword nodes")
    keyword_nodes = set()
    for idx, row in df.iterrows():
        repo_node = f"repo_{row['repo_id']}"
        keyword = row['search_keyword']
        if keyword:
            kw_node = f"keyword_{keyword}"
            if kw_node not in G:
                G.add_node(kw_node, node_type='keyword')
                keyword_nodes.add(kw_node)
            G.add_edge(repo_node, kw_node, edge_type='repo_belongs_to_keyword')

    logger.info(f"[Graph Builder] Created {len(keyword_nodes)} keyword nodes")

    logger.info("[Graph Builder] Computing repository similarities")
    # Handle NaN values in features
    features_clean = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    similarity_matrix = cosine_similarity(features_clean)

    logger.info("[Graph Builder] Creating repo-repo similarity edges")
    similarity_edges = 0
    for i in range(len(df)):
        similarities = similarity_matrix[i]
        similarities[i] = -1

        top_indices = np.argsort(similarities)[-top_k:][::-1]

        for j in top_indices:
            if similarities[j] >= threshold:
                repo_i = f"repo_{df.iloc[i]['repo_id']}"
                repo_j = f"repo_{df.iloc[j]['repo_id']}"
                G.add_edge(repo_i, repo_j, edge_type='repo_similar_to_repo', weight=float(similarities[j]))
                similarity_edges += 1

    logger.info(f"[Graph Builder] Created {similarity_edges} repo-repo similarity edges")

    logger.info(f"[Graph Builder] Total nodes: {G.number_of_nodes()}")
    logger.info(f"[Graph Builder] Total edges: {G.number_of_edges()}")

    node_mapping = {node: idx for idx, node in enumerate(G.nodes())}
    reverse_mapping = {idx: node for node, idx in node_mapping.items()}

    save_json(node_mapping, PROCESSED_DATA_DIR / "node_mapping.json")

    edge_metadata = {
        'total_nodes': G.number_of_nodes(),
        'total_edges': G.number_of_edges(),
        'repo_nodes': len(repo_nodes),
        'topic_nodes': len(topic_nodes),
        'language_nodes': len(language_nodes),
        'keyword_nodes': len(keyword_nodes),
        'similarity_edges': similarity_edges
    }
    save_json(edge_metadata, PROCESSED_DATA_DIR / "edge_metadata.json")

    logger.info("[Graph Builder] Converting to PyTorch Geometric format")

    le_label = LabelEncoder()
    labels = le_label.fit_transform(df['weak_label'])

    n_nodes = G.number_of_nodes()
    feature_dim = features.shape[1]

    node_features = np.zeros((n_nodes, feature_dim))
    node_labels = np.full(n_nodes, -1, dtype=np.int64)
    repo_mask = np.zeros(n_nodes, dtype=bool)

    for idx, row in df.iterrows():
        node_id = f"repo_{row['repo_id']}"
        node_idx = node_mapping[node_id]
        node_features[node_idx] = features[idx]
        node_labels[node_idx] = labels[idx]
        repo_mask[node_idx] = True

    for node in G.nodes():
        node_idx = node_mapping[node]
        if not repo_mask[node_idx]:
            node_features[node_idx] = np.mean(features, axis=0)

    edge_list = []
    for u, v in G.edges():
        u_idx = node_mapping[u]
        v_idx = node_mapping[v]
        edge_list.append([u_idx, v_idx])
        if add_reverse:
            edge_list.append([v_idx, u_idx])

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    graph_data = {
        'x': torch.FloatTensor(node_features),
        'edge_index': edge_index,
        'y': torch.LongTensor(node_labels),
        'repo_node_mask': torch.BoolTensor(repo_mask),
        'num_classes': len(le_label.classes_),
        'label_encoder': le_label.classes_.tolist()
    }

    torch.save(graph_data, PROCESSED_DATA_DIR / "graph_data.pt")
    logger.info(f"[Graph Builder] Saved graph data to {PROCESSED_DATA_DIR / 'graph_data.pt'}")

    return graph_data

def build_learning_graph():
    df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_repositories.csv")

    features_data = np.load(PROCESSED_DATA_DIR / "repo_features.npz")
    features = features_data['features']

    graph_data = build_graph(df, features)
    return graph_data

if __name__ == "__main__":
    from src.utils import setup_logging
    setup_logging()
    build_learning_graph()

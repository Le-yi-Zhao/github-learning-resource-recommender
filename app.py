import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.config import PROCESSED_DATA_DIR, METRICS_DIR, FIGURES_DIR, RECOMMENDATIONS_DIR
from src.utils import load_json

st.set_page_config(page_title="GitHub Learning Resource Recommender", layout="wide")

@st.cache_data
def load_data():
    try:
        df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_repositories.csv")
        return df
    except:
        return None

@st.cache_data
def load_metrics():
    try:
        classification = load_json(METRICS_DIR / "classification_metrics.json")
        recommendation = load_json(METRICS_DIR / "recommendation_metrics.json")
        label_dist = load_json(METRICS_DIR / "label_distribution.json")
        edge_metadata = load_json(PROCESSED_DATA_DIR / "edge_metadata.json")
        return classification, recommendation, label_dist, edge_metadata
    except:
        return None, None, None, None

@st.cache_resource
def load_recommender():
    try:
        from src.recommender import GNNRecommender
        return GNNRecommender()
    except Exception as e:
        st.error(f"Failed to load recommender: {e}")
        return None

st.title("🎓 GitHub Learning Resource Recommender")
st.markdown("### Based on Graph Neural Networks (GraphSAGE)")

tabs = st.tabs(["📊 Overview", "📚 Dataset", "🕸️ Graph", "🔍 Recommendation", "📈 Evaluation"])

with tabs[0]:
    st.header("Project Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Project Information")
        st.markdown("""
        **Project Name:** GitHub Learning Resource Recommender

        **Description:** A recommendation system that uses Graph Neural Networks (GraphSAGE)
        to recommend GitHub learning repositories across three computer science topics.

        **Target Categories:**
        - 📦 Data Structures
        - 🔢 Algorithms
        - 🤖 Machine Learning

        **Model:** GraphSAGE (Graph Sample and Aggregate)

        **Data Source:** GitHub Official API
        """)

    with col2:
        st.subheader("System Architecture")
        st.markdown("""
        **Pipeline:**
        1. Data Collection (GitHub API)
        2. Data Preprocessing
        3. Weak Label Generation
        4. Feature Engineering (TF-IDF + Metadata)
        5. Graph Construction (Heterogeneous → Homogeneous)
        6. GraphSAGE Training
        7. Recommendation & Evaluation

        **Graph Structure:**
        - Node Types: repo, topic, language, keyword
        - Edge Types: has_topic, uses_language, belongs_to_keyword, similar_to
        """)

    df = load_data()
    if df is not None:
        st.subheader("Quick Statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Repositories", len(df))
        col2.metric("Categories", df['weak_label'].nunique())
        col3.metric("Languages", df['language'].nunique())
        col4.metric("Avg Stars", f"{df['stars'].mean():.0f}")

with tabs[1]:
    st.header("Dataset Overview")

    df = load_data()

    if df is None:
        st.warning("Dataset not found. Please run `python scripts/run_all.py` first.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Repositories", len(df))
        col2.metric("Unique Languages", df['language'].nunique())
        col3.metric("Total Stars", f"{df['stars'].sum():,}")

        st.subheader("Label Distribution")
        label_counts = df['weak_label'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        label_counts.plot(kind='bar', ax=ax, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_xlabel('Category')
        ax.set_ylabel('Count')
        ax.set_title('Repository Distribution by Category')
        plt.xticks(rotation=45)
        st.pyplot(fig)

        st.subheader("Language Distribution (Top 10)")
        lang_counts = df['language'].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(8, 4))
        lang_counts.plot(kind='barh', ax=ax)
        ax.set_xlabel('Count')
        ax.set_ylabel('Language')
        ax.set_title('Top 10 Programming Languages')
        st.pyplot(fig)

        st.subheader("Stars Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(np.log1p(df['stars']), bins=30, edgecolor='black')
        ax.set_xlabel('log(Stars + 1)')
        ax.set_ylabel('Frequency')
        ax.set_title('Repository Stars Distribution (Log Scale)')
        st.pyplot(fig)

        st.subheader("Repository Sample")
        display_df = df[['full_name', 'description', 'weak_label', 'stars', 'language']].head(20)
        st.dataframe(display_df, use_container_width=True)

with tabs[2]:
    st.header("Graph Structure")

    classification, recommendation, label_dist, edge_metadata = load_metrics()

    if edge_metadata is None:
        st.warning("Graph metadata not found. Please run `python scripts/run_all.py` first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Nodes", edge_metadata['total_nodes'])
        col2.metric("Total Edges", edge_metadata['total_edges'])
        col3.metric("Repo Nodes", edge_metadata['repo_nodes'])
        col4.metric("Similarity Edges", edge_metadata['similarity_edges'])

        st.subheader("Node Type Distribution")
        node_data = {
            'Node Type': ['Repository', 'Topic', 'Language', 'Keyword'],
            'Count': [
                edge_metadata['repo_nodes'],
                edge_metadata['topic_nodes'],
                edge_metadata['language_nodes'],
                edge_metadata['keyword_nodes']
            ]
        }
        node_df = pd.DataFrame(node_data)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(node_df['Node Type'], node_df['Count'], color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        ax.set_ylabel('Count')
        ax.set_title('Graph Node Type Distribution')
        plt.xticks(rotation=45)
        st.pyplot(fig)

        st.subheader("Graph Statistics")
        avg_degree = (edge_metadata['total_edges'] * 2) / edge_metadata['total_nodes']
        st.markdown(f"""
        - **Average Node Degree:** {avg_degree:.2f}
        - **Graph Density:** {(edge_metadata['total_edges'] / (edge_metadata['total_nodes'] * (edge_metadata['total_nodes'] - 1) / 2)):.6f}
        - **Repo-Repo Similarity Edges:** {edge_metadata['similarity_edges']}
        """)

with tabs[3]:
    st.header("Repository Recommendation")

    recommender = load_recommender()

    if recommender is None:
        st.warning("Recommender not loaded. Please run `python scripts/run_all.py` first.")
    else:
        col1, col2 = st.columns([2, 1])

        with col1:
            query = st.text_input("Enter search query:", value="binary tree")

        with col2:
            top_k = st.slider("Top-K Results:", min_value=5, max_value=20, value=10)

        method = st.selectbox("Recommendation Method:", ["GNN", "TF-IDF", "Keyword"])

        if st.button("🔍 Recommend", type="primary"):
            with st.spinner("Generating recommendations..."):
                try:
                    method_map = {"GNN": "gnn", "TF-IDF": "tfidf", "Keyword": "keyword"}
                    recommendations = recommender.recommend(query, top_k=top_k, method=method_map[method])

                    st.success(f"Found {len(recommendations)} recommendations using {method} method")

                    for idx, row in recommendations.iterrows():
                        with st.container():
                            col1, col2 = st.columns([3, 1])

                            with col1:
                                st.markdown(f"### {idx + 1}. [{row['full_name']}]({row['html_url']})")
                                st.markdown(f"**Description:** {row['description'][:200]}...")
                                st.markdown(f"**Category:** {row['weak_label']} | **Language:** {row['language']}")

                                topics = row['topics']
                                if isinstance(topics, str):
                                    topics = eval(topics) if topics.startswith('[') else []
                                if topics:
                                    st.markdown(f"**Topics:** {', '.join(topics[:5])}")

                            with col2:
                                st.metric("⭐ Stars", f"{row['stars']:,}")
                                st.metric("Score", f"{row['score']:.4f}")

                            st.divider()

                except Exception as e:
                    st.error(f"Error generating recommendations: {e}")

with tabs[4]:
    st.header("Evaluation Results")

    classification, recommendation, label_dist, edge_metadata = load_metrics()

    if classification is None or recommendation is None:
        st.warning("Evaluation metrics not found. Please run `python scripts/run_all.py` first.")
    else:
        st.subheader("Classification Metrics (GraphSAGE)")

        col1, col2 = st.columns(2)
        col1.metric("Accuracy", f"{classification['accuracy']:.4f}")
        col2.metric("Macro F1", f"{classification['macro_f1']:.4f}")

        st.subheader("Per-Class Metrics")
        per_class_data = []
        for label, metrics in classification['per_class_metrics'].items():
            per_class_data.append({
                'Category': label,
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1']:.4f}"
            })
        st.table(pd.DataFrame(per_class_data))

        st.subheader("Confusion Matrix")
        cm_path = FIGURES_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.info("Confusion matrix image not found.")

        st.subheader("Recommendation Metrics")

        comparison_data = []
        for method, metrics in recommendation.items():
            comparison_data.append({
                'Method': method.upper(),
                'Precision@5': f"{metrics['precision@5']:.4f}",
                'Precision@10': f"{metrics['precision@10']:.4f}",
                'Recall@5': f"{metrics['recall@5']:.4f}",
                'Recall@10': f"{metrics['recall@10']:.4f}",
                'Mean P@K': f"{metrics['mean_precision@k']:.4f}"
            })

        st.table(pd.DataFrame(comparison_data))

        st.subheader("Method Comparison")
        methods = [m['Method'] for m in comparison_data]
        p5_scores = [float(m['Precision@5']) for m in comparison_data]
        p10_scores = [float(m['Precision@10']) for m in comparison_data]

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(methods))
        width = 0.35
        ax.bar(x - width/2, p5_scores, width, label='Precision@5')
        ax.bar(x + width/2, p10_scores, width, label='Precision@10')
        ax.set_xlabel('Method')
        ax.set_ylabel('Precision')
        ax.set_title('Recommendation Method Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.legend()
        st.pyplot(fig)

st.sidebar.title("About")
st.sidebar.info("""
This system uses GraphSAGE to recommend GitHub learning resources.

**Features:**
- Real GitHub API data collection
- Automatic weak labeling
- Graph neural network training
- Multiple recommendation methods
- Comprehensive evaluation

**Categories:**
- Data Structures
- Algorithms
- Machine Learning
""")

st.sidebar.title("Instructions")
st.sidebar.markdown("""
1. Run data collection and training:
   ```bash
   python scripts/run_all.py
   ```

2. Launch this interface:
   ```bash
   streamlit run app.py
   ```

3. Use the Recommendation tab to search for repositories
""")

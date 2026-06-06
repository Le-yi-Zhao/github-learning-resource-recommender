# GitHub Learning Resource Recommender

<div align="center">

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-Production-success.svg)

**A Graph Neural Network-based System for Recommending GitHub Learning Resources**

[Features](#features) • [Installation](#installation) • [Usage](#usage) • [Results](#results) • [Documentation](#documentation)

</div>

---

## 📖 Overview

This project implements an intelligent recommendation system for GitHub learning resources using **Graph Neural Networks (GraphSAGE)**. It automatically collects, classifies, and recommends educational repositories across three main categories: Data Structures, Algorithms, and Machine Learning.

### Key Highlights

- 🎯 **1,087 curated GitHub repositories** across 3 learning categories
- 🕸️ **Heterogeneous graph** with 4,339 nodes and 19,764 edges
- 🧠 **GraphSAGE model** with 78.7% accuracy and 0.790 Macro F1
- 🚀 **61% F1 improvement** for Data Structures classification
- 💻 **Interactive Streamlit web interface** for easy exploration

## ✨ Features

### Core Capabilities

- **Automated Data Collection**: GitHub API integration for large-scale repository mining
- **Weak Supervision**: Keyword-based automatic labeling system
- **Graph-based Learning**: Heterogeneous graph with repos, topics, languages, and keywords
- **Multi-Method Comparison**: GNN, TF-IDF, and Keyword-based baselines
- **Interactive Web UI**: Real-time query and recommendation interface

### Technical Features

- Graph Neural Network (GraphSAGE) for representation learning
- Class imbalance handling with weighted loss
- Gradient clipping for training stability
- Comprehensive evaluation metrics (Precision, Recall, F1, P@K)
- Visualization and analysis tools

## 🚀 Quick Start

### Prerequisites

```bash
Python >= 3.8
CUDA-capable GPU (optional, for faster training)
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/github-learning-resource-recommender.git
cd github-learning-resource-recommender
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up GitHub token**
```bash
# Create .env file
echo "GITHUB_TOKEN=your_github_token_here" > .env
```

Get your GitHub token at: https://github.com/settings/tokens

### Usage

#### Option 1: Use Pre-trained Model (Quick Demo)

```bash
# Start the web interface
streamlit run app.py
```

Visit `http://localhost:8501` and start exploring!

#### Option 2: Train from Scratch

```bash
# Run complete pipeline
python scripts/run_all.py
```

This will:
1. Collect data from GitHub API (~30-60 min)
2. Preprocess and label data
3. Extract features and build graph
4. Train GraphSAGE model
5. Evaluate and generate recommendations

#### Option 3: Step-by-Step Execution

```bash
# 1. Data collection
python scripts/collect_data.py

# 2. Build graph
python scripts/build_graph.py

# 3. Train model
python scripts/train.py

# 4. Evaluate
python scripts/evaluate.py

# 5. Generate visualizations
python generate_visualizations.py
```

## 📊 Results

### Performance Comparison (133 → 1087 samples)

| Metric | 133 Samples | 1087 Samples | Change |
|--------|-------------|--------------|--------|
| **Accuracy** | 80.0% | **78.7%** | -1.3% |
| **Macro F1** | 0.722 | **0.790** | **+9.4%** ✅ |
| **DS F1** | 0.500 | **0.806** | **+61.1%** 🚀 |

### Category-wise Performance

| Category | Precision | Recall | F1 Score |
|----------|-----------|--------|----------|
| **Algorithms** | 0.690 | 0.892 | **0.779** |
| **Data Structures** | 0.906 | 0.725 | **0.806** |
| **Machine Learning** | 0.875 | 0.712 | **0.785** |

### Recommendation Performance

| Method | Precision@5 | Precision@10 |
|--------|-------------|--------------|
| **GNN** | **73.3%** | **75.0%** |
| TF-IDF | 68.3% | 69.2% |
| Keyword | 68.3% | 68.3% |

See detailed results in `outputs/metrics/` and `数据扩展最终报告.md`

## 🏗️ Project Structure

```
github-learning-resource-recommender/
├── app.py                          # Streamlit web interface
├── config.yaml                     # Configuration file
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment template
│
├── src/                           # Source code
│   ├── config.py                  # Config loader
│   ├── data_collection.py         # GitHub API client
│   ├── preprocessing.py           # Data cleaning
│   ├── weak_labeling.py          # Auto-labeling
│   ├── feature_engineering.py    # Feature extraction
│   ├── graph_builder.py          # Graph construction
│   ├── dataset.py                # PyTorch dataset
│   ├── model.py                  # GraphSAGE model
│   ├── train_gnn.py              # Training loop
│   ├── baselines.py              # Baseline methods
│   ├── recommender.py            # Recommendation engine
│   ├── evaluation.py             # Metrics computation
│   └── utils.py                  # Utilities
│
├── scripts/                       # Execution scripts
│   ├── run_all.py                # Complete pipeline
│   ├── collect_data.py           # Data collection
│   ├── build_graph.py            # Graph building
│   ├── train.py                  # Model training
│   └── evaluate.py               # Evaluation
│
├── data/                          # Data storage
│   ├── raw/                      # Raw collected data
│   └── processed/                # Processed features & graph
│
├── outputs/                       # Results
│   ├── models/                   # Trained models
│   ├── metrics/                  # Performance metrics
│   ├── figures/                  # Visualizations
│   ├── recommendations/          # Recommendation examples
│   └── presentation/             # Presentation materials
│
├── tests/                         # Unit tests
└── docs/                          # Documentation
```

## 🔧 Configuration

Edit `config.yaml` to customize:

- **Data Collection**: Number of repositories, search keywords, minimum stars
- **Graph Construction**: Similarity threshold, edge types
- **Model**: Hidden dimensions, layers, dropout, learning rate
- **Training**: Epochs, batch size, early stopping

## 📚 Documentation

- **[使用指南.md](使用指南.md)**: Complete usage guide
- **[数据扩展最终报告.md](数据扩展最终报告.md)**: Detailed performance analysis
- **[F1优化报告.md](F1优化报告.md)**: Optimization strategies
- **[问题修复记录.md](问题修复记录.md)**: Troubleshooting guide

## 🎨 Visualizations

Generate presentation materials:

```bash
python generate_visualizations.py
```

This creates:
- Performance comparison charts
- Data scale growth visualization
- Training process curves
- Category distribution pie charts
- Improvement heatmaps
- System architecture diagram

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_preprocessing.py
```

## 📈 Key Technologies

- **PyTorch**: Deep learning framework
- **PyTorch Geometric**: Graph neural network library
- **Scikit-learn**: Machine learning utilities
- **Streamlit**: Web interface
- **Pandas & NumPy**: Data processing
- **Matplotlib & Seaborn**: Visualization
- **GitHub API**: Data source

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [TheAlgorithms](https://github.com/TheAlgorithms) for algorithm implementations
- [Awesome Machine Learning](https://github.com/josephmisiti/awesome-machine-learning) for ML resources
- PyTorch Geometric team for the excellent GNN library

## 📧 Contact

For questions or feedback:
- Open an issue on GitHub
- Email: your.email@example.com

## 🌟 Star History

If you find this project helpful, please consider giving it a star! ⭐

---

<div align="center">

**Made with ❤️ using PyTorch and Graph Neural Networks**

</div>

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import setup_logging, log_step
from src.data_collection import collect_data
from src.preprocessing import preprocess_data
from src.weak_labeling import generate_weak_labels
from src.feature_engineering import engineer_features
from src.graph_builder import build_learning_graph
from src.dataset import create_train_val_test_masks, load_graph_data
from src.train_gnn import train_gnn
from src.baselines import run_baselines
from src.recommender import generate_gnn_recommendations
from src.evaluation import evaluate_all

logger = logging.getLogger(__name__)

def main():
    setup_logging()

    logger.info("="*80)
    logger.info("GitHub Learning Resource Recommender - Complete Pipeline")
    logger.info("="*80)

    try:
        log_step("Step 1: Data Collection from GitHub API")
        collect_data()

        log_step("Step 2: Data Preprocessing")
        preprocess_data()

        log_step("Step 3: Weak Label Generation")
        generate_weak_labels()

        log_step("Step 4: Feature Engineering")
        engineer_features()

        log_step("Step 5: Graph Construction")
        build_learning_graph()

        log_step("Step 6: Creating Train/Val/Test Splits")
        graph_data = load_graph_data()
        graph_data = create_train_val_test_masks(graph_data)

        log_step("Step 7: Training GraphSAGE Model")
        train_gnn(graph_data)

        log_step("Step 8: Running Baseline Methods")
        run_baselines()

        log_step("Step 9: Generating GNN Recommendations")
        generate_gnn_recommendations()

        log_step("Step 10: Evaluation")
        evaluate_all()

        logger.info("="*80)
        logger.info("Pipeline completed successfully!")
        logger.info("="*80)
        logger.info("\nNext steps:")
        logger.info("1. Check outputs/ directory for all results")
        logger.info("2. Run 'streamlit run app.py' to launch the web interface")
        logger.info("3. Explore recommendations in the Streamlit app")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

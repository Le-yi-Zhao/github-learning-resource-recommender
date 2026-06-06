import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import logging
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from src.model import GraphSAGEClassifier
from src.config import CONFIG, MODELS_DIR, METRICS_DIR
from src.utils import save_json

logger = logging.getLogger(__name__)

def train_epoch(model, data, optimizer, device, class_weights=None):
    model.train()
    optimizer.zero_grad()

    x = data['x'].to(device)
    edge_index = data['edge_index'].to(device)
    y = data['y'].to(device)
    train_mask = data['train_mask'].to(device)

    out = model(x, edge_index)

    if class_weights is not None:
        loss = F.cross_entropy(out[train_mask], y[train_mask], weight=class_weights)
    else:
        loss = F.cross_entropy(out[train_mask], y[train_mask])

    loss.backward()

    # Gradient clipping to prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    return loss.item()

def evaluate(model, data, mask, device):
    model.eval()

    with torch.no_grad():
        x = data['x'].to(device)
        edge_index = data['edge_index'].to(device)
        y = data['y'].to(device)
        mask = mask.to(device)

        out = model(x, edge_index)
        pred = out.argmax(dim=1)

        y_true = y[mask].cpu().numpy()
        y_pred = pred[mask].cpu().numpy()

        acc = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')

    return acc, f1_macro, y_true, y_pred

def train_gnn(graph_data):
    logger.info("[Training] Starting GraphSAGE training")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"[Training] Using device: {device}")

    hidden_dim = CONFIG['training']['hidden_dim']
    num_layers = CONFIG['training']['num_layers']
    dropout = CONFIG['training']['dropout']
    epochs = CONFIG['training']['epochs']
    lr = CONFIG['training']['learning_rate']
    weight_decay = CONFIG['training']['weight_decay']
    patience = CONFIG['training']['early_stopping_patience']

    input_dim = graph_data['x'].shape[1]
    num_classes = graph_data['num_classes']

    # Calculate class weights for imbalanced data
    train_mask = graph_data['train_mask']
    y_train = graph_data['y'][train_mask].numpy()
    class_counts = np.bincount(y_train)
    total_samples = len(y_train)
    class_weights = torch.FloatTensor([total_samples / (num_classes * count) for count in class_counts]).to(device)
    logger.info(f"[Training] Class weights: {class_weights.cpu().numpy()}")

    model = GraphSAGEClassifier(input_dim, hidden_dim, num_classes, num_layers, dropout)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = 0
    patience_counter = 0
    training_log = []

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, graph_data, optimizer, device, class_weights)

        train_acc, train_f1, _, _ = evaluate(model, graph_data, graph_data['train_mask'], device)
        val_acc, val_f1, _, _ = evaluate(model, graph_data, graph_data['val_mask'], device)

        training_log.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'train_f1': train_f1,
            'val_acc': val_acc,
            'val_f1': val_f1
        })

        if epoch % 10 == 0:
            logger.info(f"[Training] Epoch {epoch:3d}, train loss {train_loss:.4f}, val macro F1 {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), MODELS_DIR / "graphsage.pt")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info(f"[Training] Early stopping at epoch {epoch}")
            break

    logger.info(f"[Training] Best validation F1: {best_val_f1:.4f}")

    model.load_state_dict(torch.load(MODELS_DIR / "graphsage.pt"))

    test_acc, test_f1, y_true, y_pred = evaluate(model, graph_data, graph_data['test_mask'], device)
    logger.info(f"[Training] Test Accuracy: {test_acc:.4f}, Test Macro F1: {test_f1:.4f}")

    label_names = graph_data['label_encoder']
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)

    classification_metrics = {
        'accuracy': float(test_acc),
        'macro_f1': float(test_f1),
        'per_class_metrics': {}
    }

    for i, label in enumerate(label_names):
        classification_metrics['per_class_metrics'][label] = {
            'precision': float(precision_per_class[i]),
            'recall': float(recall_per_class[i]),
            'f1': float(f1_per_class[i])
        }

    classification_metrics['confusion_matrix'] = cm.tolist()

    save_json(classification_metrics, METRICS_DIR / "classification_metrics.json")
    logger.info(f"[Training] Saved classification metrics")

    df_log = pd.DataFrame(training_log)
    df_log.to_csv(METRICS_DIR / "training_log.csv", index=False)
    logger.info(f"[Training] Saved training log")

    return model, classification_metrics

if __name__ == "__main__":
    from src.utils import setup_logging
    from src.dataset import load_graph_data, create_train_val_test_masks

    setup_logging()

    graph_data = load_graph_data()
    graph_data = create_train_val_test_masks(graph_data)

    model, metrics = train_gnn(graph_data)
    logger.info("Training completed successfully")

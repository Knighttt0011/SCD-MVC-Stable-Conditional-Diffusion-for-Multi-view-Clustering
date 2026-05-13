import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
import torch
from utils import run_kmeans

def cluster_accuracy(y_true, y_pred):
    """
    calculate ACC metric
    """
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    
    # linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    
    return w[row_ind, col_ind].sum() / y_pred.size

def purity_score(y_true, y_pred):
    """
    calculate Purity metric
    """
    # compute contingency matrix (also called confusion matrix)
    contingency_matrix = np.zeros((np.max(y_true) + 1, np.max(y_pred) + 1))
    for i in range(len(y_true)):
        contingency_matrix[y_true[i], y_pred[i]] += 1
    
    # return sum of max values in each column divided by total number of samples
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)

def evaluate_clustering(features, true_labels, n_clusters, random_state=42):

    """
    Clustering evaluation using run_kmeans (supports GPU)
    """
    # Ensure features is a tensor for run_kmeans check, or numpy for sklearn fallback
    if not isinstance(features, (torch.Tensor, np.ndarray)):
        features = np.array(features)

    # Run KMeans
    # run_kmeans returns (centers, labels)
    _, y_pred = run_kmeans(features, n_clusters, n_init=20, seed=random_state, verbose=False)
    
    # Convert predictions and labels to numpy for metric calculation
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
        
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()
    # Metrics
    acc = cluster_accuracy(true_labels, y_pred)
    nmi = normalized_mutual_info_score(true_labels, y_pred)
    ari = adjusted_rand_score(true_labels, y_pred)
    pur = purity_score(true_labels, y_pred)
    
    return acc, nmi, ari, pur, y_pred


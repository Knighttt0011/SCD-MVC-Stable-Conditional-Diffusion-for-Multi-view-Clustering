import os
import random
import numpy as np
import torch
import math
import csv
import datetime
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Enforce strict determinism
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)

def get_beta_schedule(beta_start, beta_end, num_diffusion_timesteps):
    # linear beta schedule
    return torch.linspace(beta_start, beta_end, num_diffusion_timesteps)

# --- new: cosine beta schedule and helpers ---
def cosine_beta_schedule(timesteps: int, s: float = 0.008):
    """
    Cosine schedule from https://arxiv.org/abs/2102.09672
    Returns betas of length `timesteps`.
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = betas.clamp(0.0001, 0.9999).to(dtype=torch.float32)
    return betas

def build_diffusion_schedules(timesteps: int, schedule_type: str = 'linear',
                              beta_start: float = 1e-4, beta_end: float = 2e-2):
    """
    Build alphas_bar_sqrt and one_minus_alphas_bar_sqrt for given schedule.
    schedule_type: 'linear' or 'cosine'
    """
    schedule_type = schedule_type.lower()
    if schedule_type == 'cosine':
        betas = cosine_beta_schedule(timesteps)
    else:
        betas = get_beta_schedule(beta_start, beta_end, timesteps)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = torch.sqrt(alphas_cumprod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1. - alphas_cumprod)
    return alphas_bar_sqrt, one_minus_alphas_bar_sqrt

def extract(a, t, x_shape):
    """
    extract values from a 1-D tensor 'a' at indices 't' and reshape to 'x_shape'
    """
    batch_size = t.shape[0]
    
    if a.device != t.device:
        a = a.to(t.device)
        
    out = a.gather(-1, t)
    
    # Reshape
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

def plot_tsne(features, labels, save_path, title='t-SNE Visualization', perplexity=40, n_iter=1000, fontsize=20):
    """
    绘制 t-SNE，可兼容不同 sklearn 版本（n_iter 或 max_iter）。
    """
    import os
    import numpy as np
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 转为 numpy
    if isinstance(features, torch.Tensor):
        feats = features.detach().cpu().numpy()
    else:
        feats = np.asarray(features)

    if isinstance(labels, torch.Tensor):
        labs = labels.detach().cpu().numpy()
    else:
        labs = np.asarray(labels)

    # 如果 feats 维度异常，尝试展开
    if feats.ndim == 3 and feats.shape[1] == 1:
        feats = feats.reshape(feats.shape[0], feats.shape[2])

    print(f"Generating t-SNE plot at {save_path}...")

    tsne_base_kwargs = dict(n_components=2, perplexity=perplexity, random_state=42, verbose=0)
    # 兼容 sklearn 不同版本的参数名
    try:
        tsne = TSNE(**{**tsne_base_kwargs, 'n_iter': int(n_iter)})
    except TypeError:
        tsne = TSNE(**{**tsne_base_kwargs, 'max_iter': int(n_iter)})

    tsne_results = tsne.fit_transform(feats)

    plt.figure(figsize=(6, 5))
    sns.scatterplot(
        x=tsne_results[:, 0], y=tsne_results[:, 1],
        hue=labs,
        palette=sns.color_palette("hls", len(np.unique(labs))),
        legend=False,
        alpha=0.8,
        s=30
    )
    # plt.xticks(fontsize=fontsize)
    # plt.yticks(fontsize=fontsize)
    plt.xticks([])
    plt.yticks([])
    
    # ensure directory exists
    dirpath = os.path.dirname(save_path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print("t-SNE plot saved.")

# --- new: offset noise helper ---
def add_offset_noise(noise: torch.Tensor, offset: float = 0.0):
    """Add a constant offset to Gaussian noise. Set offset>0 to increase diversity.
    """
    if offset == 0.0:
        return noise
    return noise + offset

def make_diffusion_setup(timesteps: int,
                         device: torch.device,
                         schedule: str = 'linear',
                         beta_start: float = 1e-4,
                         beta_end: float = 2e-2,
                         use_offset: bool = False,
                         offset: float = 0.0):
    """
    Build diffusion schedules and a noise sampling fn according to configs.
    Returns (alphas_bar_sqrt, one_minus_alphas_bar_sqrt, noise_fn)
    - schedule: 'linear' | 'cosine'
    - use_offset: whether to add offset to Gaussian noise
    - offset: magnitude of offset
    """
    alphas_bar_sqrt, one_minus_alphas_bar_sqrt = build_diffusion_schedules(
        timesteps=timesteps, schedule_type=schedule, beta_start=beta_start, beta_end=beta_end
    )
    alphas_bar_sqrt = alphas_bar_sqrt.to(device)
    one_minus_alphas_bar_sqrt = one_minus_alphas_bar_sqrt.to(device)

    def noise_fn(x: torch.Tensor):
        n = torch.randn_like(x)
        return add_offset_noise(n, offset) if use_offset else n

    return alphas_bar_sqrt, one_minus_alphas_bar_sqrt, noise_fn

def log_training_process(csv_path, epoch, total_loss, diff_loss, rec_loss, cls_loss, lr, acc=None, nmi=None, ari=None, pur=None):
    """
    Log training metrics to a CSV file.
    """
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        
        if not file_exists:
            headers = ['Timestamp', 'Epoch', 'Total Loss', 'Diff Loss', 'Rec Loss', 'Cls Loss', 'LR', 'ACC', 'NMI', 'ARI', 'PUR']
            writer.writerow(headers)
            
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = [timestamp, epoch, f"{total_loss:.6f}", f"{diff_loss:.6f}", f"{rec_loss:.6f}", f"{cls_loss:.6f}", f"{lr:.8f}"]
        
        if acc is not None:
            row.extend([f"{acc:.4f}", f"{nmi:.4f}", f"{ari:.4f}", f"{pur:.4f}"])
        else:
            row.extend(["", "", "", ""])
            
        writer.writerow(row)

def log_experiment_summary(csv_path, args, best_acc, best_nmi, best_ari, best_pur, best_epoch, num_samples=None, num_clusters=None, num_views=None):
    """
    Log experiment summary to a CSV file.
    """
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        
        if not file_exists:
            headers = ['Timestamp', 'Dataset', 'Samples', 'Clusters', 'Views', 'Backbone', 'Schedule', 'Offset', 'MLP Depth', 'Dropout', 'lambda_cls', 'lambda_rec', 'lambda_cons', 'lambda_diff', 'Cls Start Epoch', 'Best Epoch', 'Best ACC', 'Best NMI', 'Best ARI', 'Best PUR']
            writer.writerow(headers)
            
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = [
            timestamp, 
            args.mat_path, 
            num_samples if num_samples is not None else "N/A",
            num_clusters if num_clusters is not None else "N/A",
            num_views if num_views is not None else "N/A",
            args.backbone, 
            args.schedule, 
            args.offset if args.use_offset else "None", 
            getattr(args, 'mlp_depth', 'N/A'), 
            getattr(args, 'dropout', 'N/A'), 
            args.lambda_cls, 
            args.lambda_rec, 
            args.lambda_cons, 
            args.lambda_diff,
            args.cls_start_epoch,
            best_epoch,
            f"{best_acc:.4f}", 
            f"{best_nmi:.4f}", 
            f"{best_ari:.4f}",
            f"{best_pur:.4f}"
        ]
        writer.writerow(row)

def run_kmeans(x, n_clusters, n_init=10, max_iter=300, verbose=False, seed=42):
    """
    Run KMeans clustering. Uses GPU-accelerated FaissKMeans if available and input is on GPU.
    
    Args:
        x: Input data (torch.Tensor or np.ndarray)
        n_clusters: Number of clusters
        n_init: Number of initializations
        max_iter: Maximum iterations
        verbose: Whether to print progress
        seed: Random seed
        
    Returns:
        centers: Cluster centers (torch.Tensor)
        labels: Cluster labels (torch.Tensor)
    """
    # Try to use FaissKMeans if input is a cuda tensor
    if isinstance(x, torch.Tensor) and x.is_cuda:
        try:
            from torch_clustering.faiss_kmeans import FaissKMeans
            kmeans = FaissKMeans(n_clusters=n_clusters, n_init=n_init, max_iter=max_iter, verbose=verbose, random_state=seed)
            labels = kmeans.fit_predict(x)
            centers = kmeans.cluster_centers_
            return centers, labels
        except Exception as e:
            if verbose:
                print(f"Could not use FaissKMeans: {e}. Falling back to sklearn.")

    # Fallback to sklearn
    from sklearn.cluster import KMeans
    
    if isinstance(x, torch.Tensor):
        device = x.device
        x_np = x.detach().cpu().numpy()
    else:
        device = torch.device('cpu')
        x_np = x
        
    kmeans = KMeans(n_clusters=n_clusters, n_init=n_init, max_iter=max_iter, random_state=seed)
    kmeans.fit(x_np)
    
    centers = torch.from_numpy(kmeans.cluster_centers_).float().to(device)
    labels = torch.from_numpy(kmeans.labels_).long().to(device)
        
    return centers, labels
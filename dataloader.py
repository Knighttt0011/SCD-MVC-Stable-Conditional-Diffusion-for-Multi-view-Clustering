import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from typing import List, Tuple

class MultiViewDataset(Dataset):
    def __init__(self, views: List[np.ndarray], labels: np.ndarray):
        self.views = [torch.from_numpy(v).float() for v in views]
        
        labels = labels.squeeze()
        self.labels = torch.from_numpy(labels).long()
        
        N = self.labels.shape[0]
        for i, v in enumerate(self.views):
            assert v.shape[0] == N, f"View {i} shape {v.shape} mismatch samples {N}"

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        view_data = [v[idx] for v in self.views]
        return view_data, self.labels[idx]

def load_and_split_data(mat_path: str, 
                        test_size: float = 0.2, 
                        random_state: int = 42
                        ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]:
    print(f"Loading data from {mat_path}...")
    
    views = []
    
    with h5py.File(mat_path, 'r') as f:
        if 'Y' not in f.keys():
            raise KeyError("Cannot find key 'Y' in mat file.")
            
        raw_Y = f['Y'][:]
        labels = np.squeeze(raw_Y).astype(np.int64)
        labels = labels - 1  # Adjust to 0-based indexing
        num_samples = labels.shape[0]
        print(f"Found {num_samples} samples based on label Y.")

        if 'X' not in f.keys():
            raise KeyError("Cannot find key 'X' in mat file.")
            
        X_container = f['X'] 
        print(f"Key 'X' found with container shape: {X_container.shape}")

        X_refs = X_container[:] 
        
        for i, ref in enumerate(X_refs.flat):
            try:
                raw_view = f[ref][:]
                view_data = None
                
                if raw_view.shape[0] == num_samples:
                    view_data = raw_view
                    print(f"  View {i+1}: Raw shape {raw_view.shape} -> Kept as is.")
                elif raw_view.shape[-1] == num_samples:
                    view_data = raw_view.T
                    print(f"  View {i+1}: Raw shape {raw_view.shape} -> Transposed to {view_data.shape}.")
                else:
                    # squeeze (10000, 784, 1) -> (10000, 784)
                    squeezed = np.squeeze(raw_view)
                    if squeezed.shape[0] == num_samples:
                        view_data = squeezed
                        print(f"  View {i+1}: Squeezed to {view_data.shape}.")
                    elif squeezed.shape[-1] == num_samples:
                        view_data = squeezed.T
                        print(f"  View {i+1}: Squeezed & Transposed to {view_data.shape}.")
                    else:
                        print(f"  Warning: View {i+1} shape {raw_view.shape} compatible with N={num_samples}, skipping.")
                        continue
                
                views.append(view_data)
                
            except Exception as e:
                print(f"  Error loading view {i+1} from reference: {e}")

    if not views:
        raise ValueError("Failed to load any views from 'X'. Check file structure.")

    # 处理 test_size=0.0 的情况：返回全部数据作为训练集
    if test_size == 0.0:
        print(f"Using all {len(views)} views as training data (test_size=0.0)...")
        # 返回空数组作为测试集（保持返回格式一致）
        empty_views = [np.empty((0, v.shape[1]), dtype=v.dtype) for v in views]
        empty_labels = np.empty((0,), dtype=labels.dtype)
        return views, empty_views, labels, empty_labels
    
    print(f"Splitting {len(views)} views into Train/Test...")
    split_results = train_test_split(
        *views, labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state
    )
    
    train_views = []
    test_views = []
    
    for i in range(len(views)):
        train_views.append(split_results[2*i])
        test_views.append(split_results[2*i + 1])
        
    train_labels = split_results[-2]
    test_labels = split_results[-1]
    
    return train_views, test_views, train_labels, test_labels

def get_dataloaders(mat_path: str, batch_size: int = 32, test_size: float = 0.2):
    X_train, X_test, y_train, y_test = load_and_split_data(mat_path, test_size)
    
    train_dataset = MultiViewDataset(X_train, y_train)
    test_dataset = MultiViewDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, test_loader

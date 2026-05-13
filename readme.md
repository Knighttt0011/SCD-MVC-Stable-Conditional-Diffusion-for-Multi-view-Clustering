Official PyTorch implementation of **SCD-MVC: Stable Conditional Diffusion for Multi-view Clustering**.

SCD-MVC is a generative multi-view clustering framework that learns discriminative consensus representations from heterogeneous views through stable cross-view conditional diffusion and clustering-guided semantic alignment.

## Overview
Multi-view clustering aims to partition samples by integrating complementary information from multiple feature views. Existing autoencoder-based methods may produce less discriminative embeddings, while diffusion-based representation learning can suffer from instability across timesteps.

SCD-MVC addresses these challenges by introducing a stable conditional diffusion framework for multi-view clustering. The overall architecture is shown below.

<!-- 这是一张图片，ocr 内容为： -->
![](https://cdn.nlark.com/yuque/0/2026/png/40867348/1778659822645-0019d64b-8e2e-4099-bb17-b1bc0a9f7e99.png)

The proposed method mainly consists of three components:

1. **View-specific latent embedding**  
Heterogeneous input views are encoded into compact latent representations.
2. **Stable cross-view conditional diffusion**  
The target-view latent representation is generated under the condition of complementary views, enabling stable cross-view distribution modeling.
3. **Clustering-guided semantic alignment**  
The denoised representations are aligned with clustering objectives through semantic fusion and pseudo-label guidance.

## Repository Structure
```latex
SCD-MVC/
├── main.py                         # Main training and evaluation entry
├── model.py                        # SCD-MVC model definitions
├── dataloader.py                   # Dataset loading utilities
├── evaluation.py                   # Clustering evaluation metrics
├── utils.py                        # Utility functions
├── Hdigit.mat                      # Example multi-view dataset file
├── assets/
│   └── framework.png               # Overall framework figure
└── torch_clustering/               # Clustering utilities
    ├── beta_mixture.py
    ├── faiss_kmeans.py
    ├── gaussian_mixture.py
    ├── __base__.py
    └── kmeans/
        ├── kmeans.py
        └── kmeans_plus_plus.py
```

## Requirements
The code is implemented in Python with PyTorch. A typical environment can be created as follows:

```bash
conda create -n scdmvc python=3.9 -y
conda activate scdmvc
pip install -r requirements.txt
```

Core dependencies include:

+ Python >= 3.8
+ PyTorch >= 1.10
+ NumPy
+ SciPy
+ scikit-learn
+ munkres
+ matplotlib
+ faiss-cpu, optional, only if FAISS-based K-means is used

## Dataset Preparation
The released code archive includes `Hdigit.mat` as an example multi-view dataset.

To use additional datasets, please organize the data following the format used in `dataloader.py`, and update the dataset path or configuration in `main.py`.

## Usage
Run the main script:

```bash
python main.py
```

If command-line arguments are not provided in the released version, please configure the dataset name, dataset path, training epochs, and hyperparameters directly in `main.py`.

## Evaluation Metrics
The code reports three commonly used clustering metrics:

+ **ACC:** clustering accuracy computed after optimal label permutation matching.
+ **NMI:** normalized mutual information.
+ **PUR:** clustering purity.

## Main Results
The following average results are reported in the paper across nine benchmark datasets:

| Method | ACC | NMI | PUR |
| --- | ---: | ---: | ---: |
| Best baseline average | 0.6711 | 0.5190 | 0.7247 |
| SCD-MVC | **0.7838** | **0.5858** | **0.7979** |
| Improvement | +13.09% | +6.68% | +7.32% |


## Reproducibility Notes
To improve reproducibility, please note the following settings:

+ Use the same dataset splits and preprocessing protocol as described in the paper.
+ Standardize feature vectors to zero mean and unit variance.
+ Fix the random seed when comparing different methods.
+ Report the mean and standard deviation over multiple runs when possible.
+ Use the same GPU and CUDA configuration for runtime comparisons.

## License
Please choose an appropriate license before public release.

If all code is authored by the paper authors and can be released permissively, the MIT License is a common choice for academic research code. If any third-party code is included, please preserve its original license and attribution.




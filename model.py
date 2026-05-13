import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from sklearn.cluster import KMeans
from utils import extract, add_offset_noise, run_kmeans

# key activation functions
class MPSiLU(nn.Module):
    def forward(self, x):
        return F.silu(x) / 0.596

def get_activation(act_name):
    act_name = act_name.lower()
    if act_name == 'relu':
        return nn.ReLU()
    elif act_name == 'gelu':
        return nn.GELU()
    elif act_name == 'silu':
        return nn.SiLU()
    elif act_name == 'mpsilu':
        return MPSiLU()
    else:
        raise ValueError(f"Unknown activation function: {act_name}")

def get_norm(norm_type, dim):
    norm_type = norm_type.lower()
    if norm_type == 'batchnorm':
        return nn.BatchNorm1d(dim)
    elif norm_type == 'layernorm':
        return nn.LayerNorm(dim)
    elif norm_type == 'none':
        return nn.Identity()
    else:
        raise ValueError(f"Unknown normalization type: {norm_type}")

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device # time是一个张量，看看它在CPU还是GPU上
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# --- DiT Components with Flash Attention ---
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # (B, H, N, D)

        # Flash Attention (F.scaled_dot_product_attention supports flash attention automatically)
        x = F.scaled_dot_product_attention(q, k, v)
        
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def modulate(self, x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(self.modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(self.modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class DiTDenoiser(nn.Module):
    def __init__(self, input_dim, condition_dim, time_emb_dim=64, hidden_size=256, depth=4, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        self.cond_proj = nn.Linear(condition_dim, hidden_size)
        
        # Config for sequence
        self.seq_len = 4
        self.hidden_size = hidden_size
        
        self.input_proj = nn.Linear(input_dim, self.seq_len * hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, hidden_size))
        
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)
        ])
        
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.final_linear = nn.Linear(hidden_size * self.seq_len, input_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_adaLN[-1].weight, 0)
        nn.init.constant_(self.final_adaLN[-1].bias, 0)

    def modulate(self, x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x, t, condition):
        t_emb = self.time_mlp(t)
        c_emb = self.cond_proj(condition)
        c = t_emb + c_emb
        
        x = self.input_proj(x).reshape(-1, self.seq_len, self.hidden_size)
        x = x + self.pos_embed
        
        for block in self.blocks:
            x = block(x, c)
            
        shift, scale = self.final_adaLN(c).chunk(2, dim=1)
        x = self.modulate(self.final_norm(x), shift, scale)
        
        x = x.reshape(x.shape[0], -1)
        x = self.final_linear(x)
        
        return x

# Encoder
class FeatureEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, act_name='relu', norm_type='batchnorm', deep_threshold=1000):
        super().__init__()
        
        layers = []
        
        # 策略：如果输入维度很大，先进行降维和深层特征提取
        if input_dim > deep_threshold:
            # 第一层：Input -> Hidden
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name),
                nn.Dropout(0.1) # 增加一点Dropout防止过拟合
            ])
            
            # 第二层（额外层）：Hidden -> Hidden
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            
            # 第三层（额外层）：Hidden -> Hidden
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            
            # 此时特征维度已经是 hidden_dim
            current_dim = hidden_dim
        else:
            # 维度正常，直接作为输入
            current_dim = input_dim

        # 标准层：Current -> Hidden -> Latent
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, latent_dim),
            get_norm(norm_type, latent_dim),
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    
class FeatureEncoder_v2(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, act_name='relu', norm_type='batchnorm', deep_threshold=1000):
        super().__init__()
        
        layers = []
        
        # 策略：如果输入维度很大，先进行降维和深层特征提取
        if input_dim > deep_threshold:
            # print(f"Input dim {input_dim} > {deep_threshold}, using deep encoder.")
            # 第一层：Input -> Hidden
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name),
                nn.Dropout(0.1) # 增加一点Dropout防止过拟合
            ])
            
            # 第二层（额外层）：Hidden -> Hidden
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            
            # 此时特征维度已经是 hidden_dim
            current_dim = hidden_dim
        else:
            # 维度正常，直接作为输入
            current_dim = input_dim

        # 标准层：Current -> Hidden -> Latent
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, latent_dim),
            get_norm(norm_type, latent_dim),
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    
class FeatureEncoder_v3(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, act_name='relu', norm_type='batchnorm', deep_threshold=1000, small_threshold=20):
        super().__init__()
        
        layers = []
        current_dim = input_dim
        
        # 策略1：如果输入维度很小，先进行升维
        if input_dim < small_threshold:
            # 小维度增强：Input -> 64 -> 128 (假设中间层为64和128)
            small_hidden_1 = 64
            small_hidden_2 = 128
            layers.extend([
                nn.Linear(input_dim, small_hidden_1),
                get_norm(norm_type, small_hidden_1),
                get_activation(act_name),
                nn.Linear(small_hidden_1, small_hidden_2),
                get_norm(norm_type, small_hidden_2),
                get_activation(act_name),
            ])
            current_dim = small_hidden_2
            
        # 策略2：如果输入维度很大，先进行降维和深层特征提取
        elif input_dim > deep_threshold:
            # 第一层：Input -> Hidden
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name),
            ])
            
            # 额外层
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            current_dim = hidden_dim

        # 标准层：Current -> Hidden -> Latent
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, latent_dim),
            get_norm(norm_type, latent_dim),
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# Noise prediction decoder
class ConditionalDiffusionMLP(nn.Module):
    def __init__(self, input_dim, condition_dim, time_emb_dim=64, hidden_dim=1024, act_name='relu', norm_type='batchnorm'):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            get_activation(act_name)
        )
        
        concat_dim = input_dim + time_emb_dim + condition_dim
        
        self.input_proj = nn.Linear(concat_dim, hidden_dim)
        
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name)
        )
        
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name)
        )
        
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t, condition):
        t_emb = self.time_mlp(t)
        x_input = torch.cat([x, t_emb, condition], dim=1)
        
        h = self.input_proj(x_input)
        h = h + self.block1(h)
        h = h + self.block2(h)
        
        return self.output_proj(h)

# v1 model: use x_start
class MultiViewDiffusionModel(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm'
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        
        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        self.denoisers = nn.ModuleList([
            ConditionalDiffusionMLP(
                input_dim=dim, 
                condition_dim=latent_dim, 
                time_emb_dim=time_emb_dim,
                hidden_dim=diff_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt):
        total_loss = 0.0
        latents = [enc(v) for enc, v in zip(self.encoders, views)]
        
        for i in range(self.num_views):
            x_start = views[i]
            noise = noise_list[i]
            
            coeff1 = extract(alphas_bar_sqrt, t, x_start.shape)
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, x_start.shape)
            x_t = coeff1 * x_start + coeff2 * noise
            
            other_view_idx = (i + 1) % self.num_views
            condition = latents[other_view_idx]
            
            noise_pred = self.denoisers[i](x_t, t, condition)
            
            loss = F.mse_loss(noise_pred, noise)
            total_loss += loss
            
        return total_loss

    def get_fused_representation(self, views):
        self.eval()
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, views)]
            fused = torch.cat(latents, dim=1)
        return fused



## v2 model: use latent space for diffusion
# reconstruction decoder
class DataDecoder(nn.Module):
    def __init__(self, latent_dim, output_dim, hidden_dim=512, act_name='relu', norm_type='batchnorm'):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, z):
        return self.net(z)

class MultiViewDiffusionModel_v2(nn.Module):
    def __init__(
        self, 
        view_dims, # view_dims是一个列表，包含每个视图的维度，这里view_dims为[784, 256]
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Classifiers for clustering loss
        # self.classifiers = nn.Linear(latent_dim, self.n_clusters)

        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in view_dims
        ])
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # Initialize losses as tensors to avoid type issues
        device = views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, views)] # encoders是FeatureEncoder，v是视图数据，enc(v)是编码后的特征
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Calculate distances to cluster centers
            # fused_features: [B, D], cluster_centers: [K, D]
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) # decoders是DataDecoder，latents_z0[i]是编码后的特征，x_recon是解码后的视图数据
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] # z_start是编码后的特征
            noise = add_offset_noise(torch.randn_like(z_start), offset) # 使用偏移噪声
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) # alphas_bar_sqrt是alpha的累积乘积，t是时间步长，z_start.shape是编码后的特征的形状，为[batch_size, latent_dim]，coeff1的形状为[batch_size, 1]
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) # one_minus_alphas_bar_sqrt是1-alpha的累积乘积，t是时间步长，z_start.shape是编码后的特征的形状
            z_t = coeff1 * z_start + coeff2 * noise # z_t是带噪声的编码后的特征，shape为[batch_size, latent_dim]
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views # 选择另一个视图作为条件，例如：视图0用视图1的条件，视图1用视图0的条件
            condition = latents_z0[other_view_idx] # condition是另一个视图的编码后的特征
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                # Use denoised feature: z_t - predicted_noise
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
            # # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
            #     seq_list = []
            #     for j in range(self.num_views):
            #         if i == j:
            #             seq_list.append(denoised_feature.unsqueeze(1))
            #         else:
            #             # Use the clean latent for other views to provide context
            #             seq_list.append(latents_z0[j].unsqueeze(1))
                
            #     # [batch_size, num_views, latent_dim]
            #     sequence = torch.cat(seq_list, dim=1)
                
            #     # Pass through Transformer Encoder
            #     # Output: [batch_size, num_views, latent_dim]
            #     trans_out = self.transformer(sequence)
                
            #     # Aggregate to get commonz. 
            #     # Using the output corresponding to the current view (index i) which has attended to others.
            #     commonz = trans_out[:, i, :]
                
                # Predict cluster assignment using classifier on commonz
                # predicted_logits = self.classifiers[i](commonz)  # [batch_size, n_clusters]
                predicted_logits = self.classifiers[i](denoised_feature)
                # Cross-entropy loss
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        # need hyperparameter analysis, add args.lambda_1
        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        """
        Compute global cluster centers using the entire dataset.
        Should be called at the beginning of each epoch (or when appropriate).
        """
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 过滤视图
        if len(views) == self.num_views:
             active_views = views
        else:
             active_views = [views[i] for i in self.valid_view_indices]

        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 过滤视图
        if len(views) == self.num_views:
             active_views = views
        else:
             active_views = [views[i] for i in self.valid_view_indices]
             
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

class MultiViewDiffusionModel_v3(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        min_dim_threshold=50, # 最小维度阈值，低于此维度的视图将被忽略
        deep_dim_threshold=1000 # 深度编码器阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 1. 筛选有效视图
        self.valid_view_indices = [i for i, dim in enumerate(view_dims) if dim >= min_dim_threshold]
        self.kept_view_dims = [view_dims[i] for i in self.valid_view_indices]
        
        if len(self.valid_view_indices) < self.num_views:
            print(f"Warning: Filtered out {self.num_views - len(self.valid_view_indices)} views due to low dimensionality (<{min_dim_threshold}).")
            print(f"Original dims: {view_dims}")
            print(f"Kept dims: {self.kept_view_dims}")
        
        # 更新 num_views 为有效视图数量
        self.num_views = len(self.kept_view_dims)
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 2. 初始化子模块，只针对有效视图
        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold
            ) for dim in self.kept_view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in self.kept_view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in self.kept_view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in self.kept_view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in self.kept_view_dims
        ])
        
        # Transformer (optional, if used)
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views 
            condition = latents_z0[other_view_idx] 
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                predicted_logits = self.classifiers[i](denoised_feature)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views
             
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

class MultiViewDiffusionModel_v4(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        min_dim_threshold=50, # 最小维度阈值，低于此维度的视图将被忽略
        deep_dim_threshold=1000 # 深度编码器阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 1. 筛选有效视图
        self.valid_view_indices = [i for i, dim in enumerate(view_dims) if dim >= min_dim_threshold]
        self.kept_view_dims = [view_dims[i] for i in self.valid_view_indices]
        
        if len(self.valid_view_indices) < self.num_views:
            print(f"Warning: Filtered out {self.num_views - len(self.valid_view_indices)} views due to low dimensionality (<{min_dim_threshold}).")
            print(f"Original dims: {view_dims}")
            print(f"Kept dims: {self.kept_view_dims}")
        
        # 更新 num_views 为有效视图数量
        self.num_views = len(self.kept_view_dims)
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 2. 初始化子模块，只针对有效视图
        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold
            ) for dim in self.kept_view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in self.kept_view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in self.kept_view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in self.kept_view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in self.kept_view_dims
        ])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views 
            condition = latents_z0[other_view_idx] 
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
                # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
                seq_list = []
                for j in range(self.num_views):
                    if i == j:
                        seq_list.append(denoised_feature.unsqueeze(1))
                    else:
                        # Use the clean latent for other views to provide context
                        seq_list.append(latents_z0[j].unsqueeze(1))
                
                # [batch_size, num_views, latent_dim]
                sequence = torch.cat(seq_list, dim=1)
                
                # Pass through Transformer Encoder
                trans_out = self.transformer(sequence)
                
                # Aggregate to get z_cons. 
                # Using the output corresponding to the current view (index i)
                z_cons = trans_out[:, i, :]
                
                predicted_logits = self.classifiers[i](z_cons)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views
             
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

class MultiViewDiffusionModel_v5(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        deep_dim_threshold=5000, # 深度编码器阈值
        small_dim_threshold=20   # 小维度增强阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 不再筛选视图，保留所有视图
        self.view_dims = view_dims
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 初始化子模块，使用 FeatureEncoder_v3
        self.encoders = nn.ModuleList([
            FeatureEncoder_v3(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold,
                small_threshold=small_dim_threshold
            ) for dim in view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in view_dims
        ])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # 不再过滤视图
        active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views 
            condition = latents_z0[other_view_idx] 
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
                # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
                seq_list = []
                for j in range(self.num_views):
                    if i == j:
                        seq_list.append(denoised_feature.unsqueeze(1))
                    else:
                        # Use the clean latent for other views to provide context
                        seq_list.append(latents_z0[j].unsqueeze(1))
                
                # [batch_size, num_views, latent_dim]
                sequence = torch.cat(seq_list, dim=1)
                
                # Pass through Transformer Encoder
                trans_out = self.transformer(sequence)
                
                # Aggregate to get z_cons. 
                # Using the output corresponding to the current view (index i)
                z_cons = trans_out[:, i, :]
                
                predicted_logits = self.classifiers[i](z_cons)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 不再过滤视图
        active_views = views
        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 不再过滤视图
        active_views = views
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from sklearn.cluster import KMeans
from utils import extract, add_offset_noise, run_kmeans

# key activation functions
class MPSiLU(nn.Module):
    def forward(self, x):
        return F.silu(x) / 0.596

def get_activation(act_name):
    act_name = act_name.lower()
    if act_name == 'relu':
        return nn.ReLU()
    elif act_name == 'gelu':
        return nn.GELU()
    elif act_name == 'silu':
        return nn.SiLU()
    elif act_name == 'mpsilu':
        return MPSiLU()
    else:
        raise ValueError(f"Unknown activation function: {act_name}")

def get_norm(norm_type, dim):
    norm_type = norm_type.lower()
    if norm_type == 'batchnorm':
        return nn.BatchNorm1d(dim)
    elif norm_type == 'layernorm':
        return nn.LayerNorm(dim)
    elif norm_type == 'none':
        return nn.Identity()
    else:
        raise ValueError(f"Unknown normalization type: {norm_type}")

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device # time是一个张量，看看它在CPU还是GPU上
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# --- DiT Components with Flash Attention ---
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # (B, H, N, D)

        # Flash Attention (F.scaled_dot_product_attention supports flash attention automatically)
        x = F.scaled_dot_product_attention(q, k, v)
        
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def modulate(self, x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(self.modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(self.modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class DiTDenoiser(nn.Module):
    def __init__(self, input_dim, condition_dim, time_emb_dim=64, hidden_size=256, depth=4, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        self.cond_proj = nn.Linear(condition_dim, hidden_size)
        
        # Config for sequence
        self.seq_len = 4
        self.hidden_size = hidden_size
        
        self.input_proj = nn.Linear(input_dim, self.seq_len * hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, hidden_size))
        
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)
        ])
        
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.final_linear = nn.Linear(hidden_size * self.seq_len, input_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_adaLN[-1].weight, 0)
        nn.init.constant_(self.final_adaLN[-1].bias, 0)

    def modulate(self, x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x, t, condition):
        t_emb = self.time_mlp(t)
        c_emb = self.cond_proj(condition)
        c = t_emb + c_emb
        
        x = self.input_proj(x).reshape(-1, self.seq_len, self.hidden_size)
        x = x + self.pos_embed
        
        for block in self.blocks:
            x = block(x, c)
            
        shift, scale = self.final_adaLN(c).chunk(2, dim=1)
        x = self.modulate(self.final_norm(x), shift, scale)
        
        x = x.reshape(x.shape[0], -1)
        x = self.final_linear(x)
        
        return x

# Encoder
class FeatureEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, act_name='relu', norm_type='batchnorm', deep_threshold=1000):
        super().__init__()
        
        layers = []
        
        # 策略：如果输入维度很大，先进行降维和深层特征提取
        if input_dim > deep_threshold:
            # 第一层：Input -> Hidden
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name),
                nn.Dropout(0.1) # 增加一点Dropout防止过拟合
            ])
            
            # 第二层（额外层）：Hidden -> Hidden
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            
            # 第三层（额外层）：Hidden -> Hidden
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            
            # 此时特征维度已经是 hidden_dim
            current_dim = hidden_dim
        else:
            # 维度正常，直接作为输入
            current_dim = input_dim

        # 标准层：Current -> Hidden -> Latent
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, latent_dim),
            get_norm(norm_type, latent_dim),
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    
class FeatureEncoder_v2(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, act_name='relu', norm_type='batchnorm', deep_threshold=1000):
        super().__init__()
        
        layers = []
        
        # 策略：如果输入维度很大，先进行降维和深层特征提取
        if input_dim > deep_threshold:
            # print(f"Input dim {input_dim} > {deep_threshold}, using deep encoder.")
            # 第一层：Input -> Hidden
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name),
                nn.Dropout(0.1) # 增加一点Dropout防止过拟合
            ])
            
            # 第二层（额外层）：Hidden -> Hidden
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            
            # 此时特征维度已经是 hidden_dim
            current_dim = hidden_dim
        else:
            # 维度正常，直接作为输入
            current_dim = input_dim

        # 标准层：Current -> Hidden -> Latent
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, latent_dim),
            get_norm(norm_type, latent_dim),
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    
class FeatureEncoder_v3(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, latent_dim=256, act_name='relu', norm_type='batchnorm', deep_threshold=1000, small_threshold=20):
        super().__init__()
        
        layers = []
        current_dim = input_dim
        
        # 策略1：如果输入维度很小，先进行升维
        if input_dim < small_threshold:
            # 小维度增强：Input -> 64 -> 128 (假设中间层为64和128)
            small_hidden_1 = 64
            small_hidden_2 = 128
            layers.extend([
                nn.Linear(input_dim, small_hidden_1),
                get_norm(norm_type, small_hidden_1),
                get_activation(act_name),
                nn.Linear(small_hidden_1, small_hidden_2),
                get_norm(norm_type, small_hidden_2),
                get_activation(act_name),
            ])
            current_dim = small_hidden_2
            
        # 策略2：如果输入维度很大，先进行降维和深层特征提取
        elif input_dim > deep_threshold:
            # 第一层：Input -> Hidden
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name),
                nn.Dropout(0.1) 
            ])
            
            # 额外层
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                get_norm(norm_type, hidden_dim),
                get_activation(act_name)
            ])
            current_dim = hidden_dim

        # 标准层：Current -> Hidden -> Latent
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, latent_dim),
            get_norm(norm_type, latent_dim),
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# Noise prediction decoder
class ConditionalDiffusionMLP(nn.Module):
    def __init__(self, input_dim, condition_dim, time_emb_dim=64, hidden_dim=1024, act_name='relu', norm_type='batchnorm'):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            get_activation(act_name)
        )
        
        concat_dim = input_dim + time_emb_dim + condition_dim
        
        self.input_proj = nn.Linear(concat_dim, hidden_dim)
        
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name)
        )
        
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name)
        )
        
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t, condition):
        t_emb = self.time_mlp(t)
        x_input = torch.cat([x, t_emb, condition], dim=1)
        
        h = self.input_proj(x_input)
        h = h + self.block1(h)
        h = h + self.block2(h)
        
        return self.output_proj(h)

# v1 model: use x_start
class MultiViewDiffusionModel(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm'
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        
        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        self.denoisers = nn.ModuleList([
            ConditionalDiffusionMLP(
                input_dim=dim, 
                condition_dim=latent_dim, 
                time_emb_dim=time_emb_dim,
                hidden_dim=diff_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt):
        total_loss = 0.0
        latents = [enc(v) for enc, v in zip(self.encoders, views)]
        
        for i in range(self.num_views):
            x_start = views[i]
            noise = noise_list[i]
            
            coeff1 = extract(alphas_bar_sqrt, t, x_start.shape)
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, x_start.shape)
            x_t = coeff1 * x_start + coeff2 * noise
            
            other_view_idx = (i + 1) % self.num_views
            condition = latents[other_view_idx]
            
            noise_pred = self.denoisers[i](x_t, t, condition)
            
            loss = F.mse_loss(noise_pred, noise)
            total_loss += loss
            
        return total_loss

    def get_fused_representation(self, views):
        self.eval()
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, views)]
            fused = torch.cat(latents, dim=1)
        return fused



## v2 model: use latent space for diffusion
# reconstruction decoder
class DataDecoder(nn.Module):
    def __init__(self, latent_dim, output_dim, hidden_dim=512, act_name='relu', norm_type='batchnorm'):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            get_norm(norm_type, hidden_dim),
            get_activation(act_name),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, z):
        return self.net(z)

class MultiViewDiffusionModel_v2(nn.Module):
    def __init__(
        self, 
        view_dims, # view_dims是一个列表，包含每个视图的维度，这里view_dims为[784, 256]
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Classifiers for clustering loss
        # self.classifiers = nn.Linear(latent_dim, self.n_clusters)

        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in view_dims
        ])
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # Initialize losses as tensors to avoid type issues
        device = views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, views)] # encoders是FeatureEncoder，v是视图数据，enc(v)是编码后的特征
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Calculate distances to cluster centers
            # fused_features: [B, D], cluster_centers: [K, D]
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) # decoders是DataDecoder，latents_z0[i]是编码后的特征，x_recon是解码后的视图数据
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] # z_start是编码后的特征
            noise = add_offset_noise(torch.randn_like(z_start), offset) # 使用偏移噪声
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) # alphas_bar_sqrt是alpha的累积乘积，t是时间步长，z_start.shape是编码后的特征的形状，为[batch_size, latent_dim]，coeff1的形状为[batch_size, 1]
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) # one_minus_alphas_bar_sqrt是1-alpha的累积乘积，t是时间步长，z_start.shape是编码后的特征的形状
            z_t = coeff1 * z_start + coeff2 * noise # z_t是带噪声的编码后的特征，shape为[batch_size, latent_dim]
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views # 选择另一个视图作为条件，例如：视图0用视图1的条件，视图1用视图0的条件
            condition = latents_z0[other_view_idx] # condition是另一个视图的编码后的特征
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                # Use denoised feature: z_t - predicted_noise
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
            # # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
            #     seq_list = []
            #     for j in range(self.num_views):
            #         if i == j:
            #             seq_list.append(denoised_feature.unsqueeze(1))
            #         else:
            #             # Use the clean latent for other views to provide context
            #             seq_list.append(latents_z0[j].unsqueeze(1))
                
            #     # [batch_size, num_views, latent_dim]
            #     sequence = torch.cat(seq_list, dim=1)
                
            #     # Pass through Transformer Encoder
            #     # Output: [batch_size, num_views, latent_dim]
            #     trans_out = self.transformer(sequence)
                
            #     # Aggregate to get commonz. 
            #     # Using the output corresponding to the current view (index i) which has attended to others.
            #     commonz = trans_out[:, i, :]
                
                # Predict cluster assignment using classifier on commonz
                # predicted_logits = self.classifiers[i](commonz)  # [batch_size, n_clusters]
                predicted_logits = self.classifiers[i](denoised_feature)
                # Cross-entropy loss
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        # need hyperparameter analysis, add args.lambda_1
        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        """
        Compute global cluster centers using the entire dataset.
        Should be called at the beginning of each epoch (or when appropriate).
        """
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 过滤视图
        if len(views) == self.num_views:
             active_views = views
        else:
             active_views = [views[i] for i in self.valid_view_indices]

        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 过滤视图
        if len(views) == self.num_views:
             active_views = views
        else:
             active_views = [views[i] for i in self.valid_view_indices]
             
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

class MultiViewDiffusionModel_v3(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        min_dim_threshold=50, # 最小维度阈值，低于此维度的视图将被忽略
        deep_dim_threshold=1000 # 深度编码器阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 1. 筛选有效视图
        self.valid_view_indices = [i for i, dim in enumerate(view_dims) if dim >= min_dim_threshold]
        self.kept_view_dims = [view_dims[i] for i in self.valid_view_indices]
        
        if len(self.valid_view_indices) < self.num_views:
            print(f"Warning: Filtered out {self.num_views - len(self.valid_view_indices)} views due to low dimensionality (<{min_dim_threshold}).")
            print(f"Original dims: {view_dims}")
            print(f"Kept dims: {self.kept_view_dims}")
        
        # 更新 num_views 为有效视图数量
        self.num_views = len(self.kept_view_dims)
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 2. 初始化子模块，只针对有效视图
        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold
            ) for dim in self.kept_view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in self.kept_view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in self.kept_view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in self.kept_view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in self.kept_view_dims
        ])
        
        # Transformer (optional, if used)
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views 
            condition = latents_z0[other_view_idx] 
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                predicted_logits = self.classifiers[i](denoised_feature)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views
             
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

class MultiViewDiffusionModel_v4(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        min_dim_threshold=50, # 最小维度阈值，低于此维度的视图将被忽略
        deep_dim_threshold=1000 # 深度编码器阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 1. 筛选有效视图
        self.valid_view_indices = [i for i, dim in enumerate(view_dims) if dim >= min_dim_threshold]
        self.kept_view_dims = [view_dims[i] for i in self.valid_view_indices]
        
        if len(self.valid_view_indices) < self.num_views:
            print(f"Warning: Filtered out {self.num_views - len(self.valid_view_indices)} views due to low dimensionality (<{min_dim_threshold}).")
            print(f"Original dims: {view_dims}")
            print(f"Kept dims: {self.kept_view_dims}")
        
        # 更新 num_views 为有效视图数量
        self.num_views = len(self.kept_view_dims)
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 2. 初始化子模块，只针对有效视图
        self.encoders = nn.ModuleList([
            FeatureEncoder(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold
            ) for dim in self.kept_view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in self.kept_view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in self.kept_view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in self.kept_view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in self.kept_view_dims
        ])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views 
            condition = latents_z0[other_view_idx] 
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
                # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
                seq_list = []
                for j in range(self.num_views):
                    if i == j:
                        seq_list.append(denoised_feature.unsqueeze(1))
                    else:
                        # Use the clean latent for other views to provide context
                        seq_list.append(latents_z0[j].unsqueeze(1))
                
                # [batch_size, num_views, latent_dim]
                sequence = torch.cat(seq_list, dim=1)
                
                # Pass through Transformer Encoder
                trans_out = self.transformer(sequence)
                
                # Aggregate to get z_cons. 
                # Using the output corresponding to the current view (index i)
                z_cons = trans_out[:, i, :]
                
                predicted_logits = self.classifiers[i](z_cons)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views

        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 过滤视图
        if len(views) > self.num_views:
             active_views = [views[i] for i in self.valid_view_indices]
        else:
             active_views = views
             
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused

class MultiViewDiffusionModel_v5(nn.Module):

    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        deep_dim_threshold=1000, # 深度编码器阈值
        small_dim_threshold=20   # 小维度增强阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 不再筛选视图，保留所有视图
        self.view_dims = view_dims
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 初始化子模块，使用 FeatureEncoder_v3
        self.encoders = nn.ModuleList([
            FeatureEncoder_v3(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold,
                small_threshold=small_dim_threshold
            ) for dim in view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=latent_dim,
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=latent_dim, 
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in view_dims
        ])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
        # 不再过滤视图
        active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            other_view_idx = (i + 1) % self.num_views 
            condition = latents_z0[other_view_idx] 
            
            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
                # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
                seq_list = []
                for j in range(self.num_views):
                    if i == j:
                        seq_list.append(denoised_feature.unsqueeze(1))
                    else:
                        # Use the clean latent for other views to provide context
                        seq_list.append(latents_z0[j].unsqueeze(1))
                
                # [batch_size, num_views, latent_dim]
                sequence = torch.cat(seq_list, dim=1)
                
                # Pass through Transformer Encoder
                trans_out = self.transformer(sequence)
                
                # Aggregate to get z_cons. 
                # Using the output corresponding to the current view (index i)
                z_cons = trans_out[:, i, :]
                
                predicted_logits = self.classifiers[i](z_cons)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 不再过滤视图
        active_views = views
        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 不再过滤视图
        active_views = views
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused
    
class MultiViewDiffusionModel_v6(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        deep_dim_threshold=1000, # 深度编码器阈值
        small_dim_threshold=20   # 小维度增强阈值
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 不再筛选视图，保留所有视图
        self.view_dims = view_dims
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 初始化子模块，使用 FeatureEncoder_v3
        self.encoders = nn.ModuleList([
            FeatureEncoder_v3(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold,
                small_threshold=small_dim_threshold
            ) for dim in view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        # 计算条件维度：所有其他视图的 latent_dim 之和
        # 如果 num_views > 1，则为 (num_views - 1) * latent_dim
        # 如果 num_views == 1，为了避免错误，保持 latent_dim (虽然逻辑上没有其他视图)
        condition_dim = latent_dim * (self.num_views - 1) if self.num_views > 1 else latent_dim

        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=condition_dim, # 修改此处
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=condition_dim, # 修改此处
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
                        nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in view_dims
        ])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, lambda_rec=1.0, lambda_diff=1.0, lambda_cons=1.0, offset: float = 0.0):
        # 不再过滤视图
        active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            # 修改条件获取逻辑：拼接除当前视图 i 之外的所有视图
            other_view_latents = []
            for j in range(self.num_views):
                if i != j:
                    other_view_latents.append(latents_z0[j])
            
            if len(other_view_latents) > 0:
                condition = torch.cat(other_view_latents, dim=1) # [B, latent_dim * (V-1)]
            else:
                # 仅当只有一个视图时（通常不应发生），使用全0或自身作为fallback
                condition = torch.zeros_like(z_start)

            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
                # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
                seq_list = []
                for j in range(self.num_views):
                    if i == j:
                        seq_list.append(denoised_feature.unsqueeze(1))
                    else:
                        # Use the clean latent for other views to provide context
                        seq_list.append(latents_z0[j].unsqueeze(1))
                
                # [batch_size, num_views, latent_dim]
                sequence = torch.cat(seq_list, dim=1)
                
                # Pass through Transformer Encoder
                trans_out = self.transformer(sequence)
                
                # Aggregate to get z_cons. 
                # Using the output corresponding to the current view (index i)
                z_cons = trans_out[:, i, :]
                
                predicted_logits = self.classifiers[i](z_cons)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = lambda_diff * diff_loss_total + lambda_rec * rec_loss_total + lambda_cls * cls_loss_total + lambda_cons * cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 不再过滤视图
        active_views = views
        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 不再过滤视图
        active_views = views
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused
    
#用于做条件视图的参数实验
class MultiViewDiffusionModel_v7(nn.Module):
    def __init__(
        self, 
        view_dims, 
        latent_dim=128, 
        enc_hidden_dim=512,    
        diff_hidden_dim=1024,  
        time_emb_dim=64,
        act_name='relu',
        norm_type='batchnorm',
        n_clusters=10,
        cls_hidden_dim=256,
        backbone='mlp',       # 'dit' or 'mlp'
        dit_depth=4,
        dit_heads=4,
        dit_hidden_dim=256,
        trans_heads=1,
        trans_layers=1,
        deep_dim_threshold=1000, # 深度编码器阈值
        small_dim_threshold=5,   # 小维度增强阈值
        n_condition_views=1      # 新增参数：作为条件的视图数量
    ):
        super().__init__()
        self.num_views = len(view_dims)
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # 确定实际使用的条件视图数量
        # 最多只能使用 num_views - 1 个其他视图
        if self.num_views > 1:
            self.k_neighbors = min(n_condition_views, self.num_views - 1)
            # 至少使用1个，除非只有一个视图
            if self.k_neighbors < 1: 
                self.k_neighbors = 1
        else:
            self.k_neighbors = 0
        
        # 不再筛选视图，保留所有视图
        self.view_dims = view_dims
        
        # Buffer for global cluster centers
        self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
        self.cluster_centers_initialized = False

        # 初始化子模块，使用 FeatureEncoder_v3
        self.encoders = nn.ModuleList([
            FeatureEncoder_v3(
                input_dim=dim, 
                hidden_dim=enc_hidden_dim, 
                latent_dim=latent_dim,
                act_name=act_name,
                norm_type=norm_type,
                deep_threshold=deep_dim_threshold,
                small_threshold=small_dim_threshold
            ) for dim in view_dims
        ])
        
        self.decoders = nn.ModuleList([
            DataDecoder(
                latent_dim=latent_dim,
                output_dim=dim,
                hidden_dim=enc_hidden_dim,
                act_name=act_name,
                norm_type=norm_type
            ) for dim in view_dims
        ])
        
        # 计算条件维度：所有其他视图的 latent_dim 之和
        # 如果 num_views > 1，则为 (num_views - 1) * latent_dim
        # 如果 num_views == 1，为了避免错误，保持 latent_dim (虽然逻辑上没有其他视图)
        condition_dim = latent_dim * self.k_neighbors if self.k_neighbors > 0 else latent_dim

        # Select backbone
        if backbone == 'dit':
            self.denoisers = nn.ModuleList([
                DiTDenoiser(
                    input_dim=latent_dim,
                    condition_dim=condition_dim, # 修改此处
                    time_emb_dim=time_emb_dim,
                    hidden_size=dit_hidden_dim,
                    depth=dit_depth,
                    num_heads=dit_heads
                ) for _ in view_dims
            ])
        elif backbone == 'mlp':
            self.denoisers = nn.ModuleList([
                ConditionalDiffusionMLP(
                    input_dim=latent_dim, 
                    condition_dim=condition_dim, # 修改此处
                    time_emb_dim=time_emb_dim,
                    hidden_dim=diff_hidden_dim,
                    act_name=act_name,
                    norm_type=norm_type
                ) for _ in view_dims
            ])
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        self.classifiers = nn.ModuleList([
                        nn.Sequential(
                nn.Linear(latent_dim, cls_hidden_dim),
                get_norm(norm_type, cls_hidden_dim),
                get_activation(act_name),
                nn.Linear(cls_hidden_dim, n_clusters)
            ) for _ in view_dims
        ])
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

    def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, lambda_rec=1.0, lambda_diff=1.0, lambda_cons=1.0, offset: float = 0.0):
        # 不再过滤视图
        active_views = views

        # Initialize losses as tensors to avoid type issues
        device = active_views[0].device
        total_loss = torch.tensor(0.0, device=device)
        rec_loss_total = torch.tensor(0.0, device=device)
        diff_loss_total = torch.tensor(0.0, device=device)
        cls_loss_total = torch.tensor(0.0, device=device)
        cons_loss_total = torch.tensor(0.0, device=device)
        
        latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
        # Get fused representation for pseudo label generation
        fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
        batch_size = fused_features.shape[0]
        
        # Generate pseudo labels using global cluster centers
        pseudo_labels = None
        if self.cluster_centers_initialized:
            # Ensure cluster_centers is a tensor
            if not isinstance(self.cluster_centers, torch.Tensor):
                 self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
            dists = torch.cdist(fused_features, self.cluster_centers)
            pseudo_labels = torch.argmin(dists, dim=1)
        
        rec_loss_total = 0.0
        for i in range(self.num_views):
            x_recon = self.decoders[i](latents_z0[i]) 
            rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

        diff_loss_total = 0.0
        cls_loss_total = 0.0
        cons_loss_total = 0.0
        
        for i in range(self.num_views):
            z_start = latents_z0[i] 
            noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
            # Current step t
            coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
            coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
            z_t = coeff1 * z_start + coeff2 * noise 
            
            # Previous step t-1
            t_prev = torch.clamp(t - 1, min=0)
            coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
            coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
            z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

            # 修改条件获取逻辑：拼接除当前视图 i 之外的所有视图
            other_view_latents = []
            if self.k_neighbors > 0:
                for k in range(1, self.k_neighbors + 1):
                    neighbor_idx = (i + k) % self.num_views
                    other_view_latents.append(latents_z0[neighbor_idx])
                
                condition = torch.cat(other_view_latents, dim=1) # [B, latent_dim * k_neighbors]
            else:
                condition = torch.zeros_like(z_start)


            noise_pred = self.denoisers[i](z_t, t, condition)
            noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
            diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
            cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
            # Clustering loss with pseudo labels from fused features
            if pseudo_labels is not None:
                denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
                # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
                seq_list = []
                for j in range(self.num_views):
                    if i == j:
                        seq_list.append(denoised_feature.unsqueeze(1))
                    else:
                        # Use the clean latent for other views to provide context
                        seq_list.append(latents_z0[j].unsqueeze(1))
                
                # [batch_size, num_views, latent_dim]
                sequence = torch.cat(seq_list, dim=1)
                
                # Pass through Transformer Encoder
                trans_out = self.transformer(sequence)
                
                # Aggregate to get z_cons. 
                # Using the output corresponding to the current view (index i)
                z_cons = trans_out[:, i, :]
                
                predicted_logits = self.classifiers[i](z_cons)
                cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
                cls_loss_total = cls_loss_total + cls_loss

        total_loss = lambda_diff * diff_loss_total + lambda_rec * rec_loss_total + lambda_cls * cls_loss_total + lambda_cons * cons_loss_total
        
        loss_dict = {
            'total_loss': total_loss,
            'diff_loss': diff_loss_total,
            'rec_loss': rec_loss_total,
            'cls_loss': cls_loss_total,
            'cons_loss':cons_loss_total
        }
            
        return total_loss, loss_dict

    def update_cluster_centers(self, dataloader):
        self.eval()
        all_features = []
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for views, _ in dataloader:
                views = [v.to(device, non_blocking=True) for v in views]
                features = self.get_fused_representation(views)
                all_features.append(features)
        
        all_features = torch.cat(all_features, dim=0)
        
        # Run KMeans
        centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

        if not isinstance(centers, torch.Tensor):
            centers = torch.from_numpy(centers).float()
            
        # Update centers
        self.cluster_centers.copy_(centers.to(device))
        self.cluster_centers_initialized = True
        self.train()
        print("Cluster centers updated.")

    def get_fused_representation_train(self, views):
        # 不再过滤视图
        active_views = views
        latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
        fused = torch.cat(latents, dim=1)
        return fused

    def get_fused_representation(self, views):
        self.eval()
        # 不再过滤视图
        active_views = views
        with torch.no_grad():
            latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
            fused = torch.cat(latents, dim=1)
        return fused
#条件视图的选择参数实验
# class MultiViewDiffusionModel_v7(nn.Module):
#     def __init__(
#         self, 
#         view_dims, 
#         latent_dim=128, 
#         enc_hidden_dim=512,    
#         diff_hidden_dim=1024,  
#         time_emb_dim=64,
#         act_name='relu',
#         norm_type='batchnorm',
#         n_clusters=10,
#         cls_hidden_dim=256,
#         backbone='mlp',       # 'dit' or 'mlp'
#         dit_depth=4,
#         dit_heads=4,
#         dit_hidden_dim=256,
#         trans_heads=1,
#         trans_layers=1,
#         deep_dim_threshold=1000, # 深度编码器阈值
#         small_dim_threshold=20,   # 小维度增强阈值
#         n_condition_views=1      # 新增参数：作为条件的视图数量
#     ):
#         super().__init__()
#         self.num_views = len(view_dims)
#         self.latent_dim = latent_dim
#         self.n_clusters = n_clusters
        
#         # 确定实际使用的条件视图数量
#         # 最多只能使用 num_views - 1 个其他视图
#         if self.num_views > 1:
#             self.k_neighbors = min(n_condition_views, self.num_views - 1)
#             # 至少使用1个，除非只有一个视图
#             if self.k_neighbors < 1: 
#                 self.k_neighbors = 1
#         else:
#             self.k_neighbors = 0

#         print(f"MultiViewDiffusionModel_v7 initialized with {self.k_neighbors} conditional views.")

#         # Buffer for global cluster centers
#         self.register_buffer('cluster_centers', torch.zeros(n_clusters, latent_dim * self.num_views))
#         self.cluster_centers_initialized = False

#         # 初始化子模块，使用 FeatureEncoder_v3
#         self.encoders = nn.ModuleList([
#             FeatureEncoder_v3(
#                 input_dim=dim, 
#                 hidden_dim=enc_hidden_dim, 
#                 latent_dim=latent_dim,
#                 act_name=act_name,
#                 norm_type=norm_type,
#                 deep_threshold=deep_dim_threshold,
#                 small_threshold=small_dim_threshold
#             ) for dim in view_dims
#         ])
        
#         self.decoders = nn.ModuleList([
#             DataDecoder(
#                 latent_dim=latent_dim,
#                 output_dim=dim,
#                 hidden_dim=enc_hidden_dim,
#                 act_name=act_name,
#                 norm_type=norm_type
#             ) for dim in view_dims
#         ])
        
#         # 计算条件维度：latent_dim * k_neighbors
#         condition_dim = latent_dim * self.k_neighbors if self.k_neighbors > 0 else latent_dim

#         # Select backbone
#         if backbone == 'dit':
#             self.denoisers = nn.ModuleList([
#                 DiTDenoiser(
#                     input_dim=latent_dim,
#                     condition_dim=condition_dim, 
#                     time_emb_dim=time_emb_dim,
#                     hidden_size=dit_hidden_dim,
#                     depth=dit_depth,
#                     num_heads=dit_heads
#                 ) for _ in view_dims
#             ])
#         elif backbone == 'mlp':
#             self.denoisers = nn.ModuleList([
#                 ConditionalDiffusionMLP(
#                     input_dim=latent_dim, 
#                     condition_dim=condition_dim,
#                     time_emb_dim=time_emb_dim,
#                     hidden_dim=diff_hidden_dim,
#                     act_name=act_name,
#                     norm_type=norm_type
#                 ) for _ in view_dims
#             ])
#         else:
#             raise ValueError(f"Unknown backbone: {backbone}")
        
#         self.classifiers = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(latent_dim, cls_hidden_dim),
#                 get_norm(norm_type, cls_hidden_dim),
#                 get_activation(act_name),
#                 nn.Linear(cls_hidden_dim, n_clusters)
#             ) for _ in view_dims
#         ])
        
#         # Transformer
#         encoder_layer = nn.TransformerEncoderLayer(d_model=latent_dim, nhead=trans_heads, dim_feedforward=latent_dim*4, batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

#     def forward_loss(self, views, t, noise_list, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, lambda_cls=1.0, offset: float = 0.0):
#         # 不再过滤视图
#         active_views = views

#         # Initialize losses as tensors to avoid type issues
#         device = active_views[0].device
#         total_loss = torch.tensor(0.0, device=device)
#         rec_loss_total = torch.tensor(0.0, device=device)
#         diff_loss_total = torch.tensor(0.0, device=device)
#         cls_loss_total = torch.tensor(0.0, device=device)
#         cons_loss_total = torch.tensor(0.0, device=device)
        
#         latents_z0 = [enc(v) for enc, v in zip(self.encoders, active_views)] 
        
#         # Get fused representation for pseudo label generation
#         fused_features = self.get_fused_representation_train(active_views)  # [batch_size, latent_dim * num_views]
#         batch_size = fused_features.shape[0]
        
#         # Generate pseudo labels using global cluster centers
#         pseudo_labels = None
#         if self.cluster_centers_initialized:
#             # Ensure cluster_centers is a tensor
#             if not isinstance(self.cluster_centers, torch.Tensor):
#                  self.cluster_centers = torch.tensor(self.cluster_centers, device=device)
#             dists = torch.cdist(fused_features, self.cluster_centers)
#             pseudo_labels = torch.argmin(dists, dim=1)
        
#         rec_loss_total = 0.0
#         for i in range(self.num_views):
#             x_recon = self.decoders[i](latents_z0[i]) 
#             rec_loss_total = rec_loss_total + F.mse_loss(x_recon, active_views[i])

#         diff_loss_total = 0.0
#         cls_loss_total = 0.0
#         cons_loss_total = 0.0
        
#         for i in range(self.num_views):
#             z_start = latents_z0[i] 
#             noise = add_offset_noise(torch.randn_like(z_start), offset) 
            
#             # Current step t
#             coeff1 = extract(alphas_bar_sqrt, t, z_start.shape) 
#             coeff2 = extract(one_minus_alphas_bar_sqrt, t, z_start.shape) 
#             z_t = coeff1 * z_start + coeff2 * noise 
            
#             # Previous step t-1
#             t_prev = torch.clamp(t - 1, min=0)
#             coeff1_prev = extract(alphas_bar_sqrt, t_prev, z_start.shape)
#             coeff2_prev = extract(one_minus_alphas_bar_sqrt, t_prev, z_start.shape)
#             z_t_prev = coeff1_prev * z_start + coeff2_prev * noise

#             # 修改条件获取逻辑：使用后续的 k_neighbors 个视图
#             other_view_latents = []
#             if self.k_neighbors > 0:
#                 for k in range(1, self.k_neighbors + 1):
#                     neighbor_idx = (i + k) % self.num_views
#                     other_view_latents.append(latents_z0[neighbor_idx])
                
#                 condition = torch.cat(other_view_latents, dim=1) # [B, latent_dim * k_neighbors]
#             else:
#                 condition = torch.zeros_like(z_start)

#             noise_pred = self.denoisers[i](z_t, t, condition)
#             noise_pred_prev = self.denoisers[i](z_t_prev, t_prev, condition)
            
#             diff_loss_total = diff_loss_total + F.mse_loss(noise_pred, noise)
#             cons_loss_total = cons_loss_total + F.mse_loss(noise_pred, noise_pred_prev)
            
#             # Clustering loss with pseudo labels from fused features
#             if pseudo_labels is not None:
#                 denoised_feature = z_t - noise_pred  # [batch_size, latent_dim]
                
#                 # Construct sequence for Transformer: [denoised_feature_i, other_view_latents...]
#                 seq_list = []
#                 for j in range(self.num_views):
#                     if i == j:
#                         seq_list.append(denoised_feature.unsqueeze(1))
#                     else:
#                         # Use the clean latent for other views to provide context
#                         seq_list.append(latents_z0[j].unsqueeze(1))
                
#                 # [batch_size, num_views, latent_dim]
#                 sequence = torch.cat(seq_list, dim=1)
                
#                 # Pass through Transformer Encoder
#                 trans_out = self.transformer(sequence)
                
#                 # Aggregate to get z_cons. 
#                 # Using the output corresponding to the current view (index i)
#                 z_cons = trans_out[:, i, :]
                
#                 predicted_logits = self.classifiers[i](z_cons)
#                 cls_loss = F.cross_entropy(predicted_logits, pseudo_labels)
#                 cls_loss_total = cls_loss_total + cls_loss

#         total_loss = diff_loss_total + 1.0 * rec_loss_total + lambda_cls * cls_loss_total + cons_loss_total
        
#         loss_dict = {
#             'total_loss': total_loss,
#             'diff_loss': diff_loss_total,
#             'rec_loss': rec_loss_total,
#             'cls_loss': cls_loss_total,
#             'cons_loss':cons_loss_total
#         }
            
#         return total_loss, loss_dict

#     def update_cluster_centers(self, dataloader):
#         self.eval()
#         all_features = []
#         device = next(self.parameters()).device
        
#         with torch.no_grad():
#             for views, _ in dataloader:
#                 views = [v.to(device, non_blocking=True) for v in views]
#                 features = self.get_fused_representation(views)
#                 all_features.append(features)
        
#         all_features = torch.cat(all_features, dim=0)
        
#         # Run KMeans
#         centers, _ = run_kmeans(all_features, n_clusters=self.n_clusters, verbose=True)

#         if not isinstance(centers, torch.Tensor):
#             centers = torch.from_numpy(centers).float()
            
#         # Update centers
#         self.cluster_centers.copy_(centers.to(device))
#         self.cluster_centers_initialized = True
#         self.train()
#         print("Cluster centers updated.")

#     def get_fused_representation_train(self, views):
#         # 不再过滤视图
#         active_views = views
#         latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
#         fused = torch.cat(latents, dim=1)
#         return fused

#     def get_fused_representation(self, views):
#         self.eval()
#         # 不再过滤视图
#         active_views = views
#         with torch.no_grad():
#             latents = [enc(v) for enc, v in zip(self.encoders, active_views)]
#             fused = torch.cat(latents, dim=1)
#         return fused    
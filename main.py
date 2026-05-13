import torch
import torch.optim as optim
import argparse
import numpy as np
from tqdm import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import csv

from dataloader import get_dataloaders, MultiViewDataset
from model import MultiViewDiffusionModel, MultiViewDiffusionModel_v2, MultiViewDiffusionModel_v3, MultiViewDiffusionModel_v6, MultiViewDiffusionModel_v7
from utils import seed_everything, get_beta_schedule, extract, make_diffusion_setup, log_training_process, log_experiment_summary, plot_tsne
from evaluation import evaluate_clustering

def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(args.mat_path, batch_size=args.batch_size, test_size=0.1)
    
    sample_batch, _ = next(iter(train_loader))
    view_dims = [v.shape[1] for v in sample_batch]

    print('-'*50)
    
    if args.model_version == 'v7':
        print(f"Initializing V7 model with n_condition_views={args.n_condition_views}")
        model = MultiViewDiffusionModel_v7(
            view_dims, 
            latent_dim=args.latent_dim,
            enc_hidden_dim=args.enc_hidden_dim,
            diff_hidden_dim=args.diff_hidden_dim,
            time_emb_dim=args.time_emb_dim,
            act_name=args.activation,
            norm_type=args.norm_type,
            n_clusters=args.n_clusters,
            cls_hidden_dim=args.cls_hidden_dim,
            backbone=args.backbone,
            dit_depth=args.dit_depth,
            dit_heads=args.dit_heads,
            dit_hidden_dim=args.dit_hidden_dim,
            n_condition_views=args.n_condition_views
        ).to(device)
    else:
        print(f"Initializing V6 model (Default)")
        model = MultiViewDiffusionModel_v6(
            view_dims, 
            latent_dim=args.latent_dim,
            enc_hidden_dim=args.enc_hidden_dim,
            diff_hidden_dim=args.diff_hidden_dim,
            time_emb_dim=args.time_emb_dim,
            act_name=args.activation,
            norm_type=args.norm_type,
            n_clusters=args.n_clusters,
            cls_hidden_dim=args.cls_hidden_dim,
            backbone=args.backbone,
            dit_depth=args.dit_depth,
            dit_heads=args.dit_heads,
            dit_hidden_dim=args.dit_hidden_dim,
        ).to(device)
    
    try:
        print("Compiling model with torch.compile...")
        model = torch.compile(model)
    except Exception as e:
        print(f"torch.compile failed: {e}. Skipping.")
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # --- use unified diffusion setup ---
    alphas_bar_sqrt, one_minus_alphas_bar_sqrt, noise_fn = make_diffusion_setup(
        timesteps=args.timesteps,
        device=device,
        schedule=args.schedule,
        use_offset=args.use_offset,
        offset=args.offset
    )
    
    print(f"Starting training...")
    
    best_acc = 0.0
    best_epoch = 0
    
    # Initialize loss tracking lists
    total_losses = []
    diff_losses = []
    rec_losses = []
    cls_losses = []

    # Initialize metric tracking lists
    acc_history = []
    nmi_history = []
    ari_history = []
    pur_history = []
    
    # CSV logging path
    csv_log_path = f"training_log_{args.model_version}_{os.path.basename(args.mat_path).replace('.mat', '')}.csv"
    
    for epoch in range(args.epochs):
        if epoch >= args.cls_start_epoch:
            # print(f"Epoch {epoch+10}: Updating cluster centers...")
            model.update_cluster_centers(train_loader)

        model.train()
        total_epoch_loss = 0
        total_epoch_diff_loss = 0
        total_epoch_rec_loss = 0
        total_epoch_cls_loss = 0
        total_epoch_cons_loss = 0
        current_lr = scheduler.get_last_lr()[0]
        
        # Determine current lambda_cls based on warm-up
        current_lambda_cls = args.lambda_cls if epoch >= args.cls_start_epoch else 0.0
        
        for views, _ in train_loader:
            views = [v.to(device, non_blocking=True) for v in views]
            batch_size = views[0].shape[0]
            
            t = torch.randint(0, args.timesteps, (batch_size,), device=device).long()
            noise_list = [noise_fn(v) for v in views]  # not used directly in v2, kept for API compat
            
            optimizer.zero_grad()
            
            loss, loss_dict = model.forward_loss(
                views, t, noise_list, 
                alphas_bar_sqrt, one_minus_alphas_bar_sqrt,
                lambda_cls=current_lambda_cls,
                offset=(args.offset if args.use_offset else 0.0)
            )
            
            # Ensure loss is a tensor before backward
            if isinstance(loss, (float, int)):
                 loss = torch.tensor(float(loss), requires_grad=True, device=device)

            loss.backward()
            optimizer.step()
            
            # Handle float or tensor for logging
            total_epoch_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
            
            def get_val(val):
                return val.item() if hasattr(val, 'item') else val

            total_epoch_diff_loss += get_val(loss_dict['diff_loss'])
            total_epoch_rec_loss += get_val(loss_dict['rec_loss'])
            total_epoch_cls_loss += get_val(loss_dict['cls_loss'])
            total_epoch_cons_loss += get_val(loss_dict['cons_loss'])
            
        scheduler.step()
        avg_loss = total_epoch_loss / len(train_loader)
        avg_diff_loss = total_epoch_diff_loss / len(train_loader)
        avg_rec_loss = total_epoch_rec_loss / len(train_loader)
        avg_cls_loss = total_epoch_cls_loss / len(train_loader)
        avg_cons_loss = total_epoch_cons_loss / len(train_loader)
        
        # Record losses
        total_losses.append(avg_loss)
        diff_losses.append(avg_diff_loss)
        rec_losses.append(avg_rec_loss)
        cls_losses.append(avg_cls_loss)
        
        if (epoch + 1) % 10 == 0:
            status = "Warm-up" if epoch < args.cls_start_epoch else "Clustering"
            print(f"Epoch [{epoch+1}/{args.epochs}] ({status}) Total: {avg_loss:.4f} | Diff: {avg_diff_loss:.4f} | Rec: {avg_rec_loss:.4f} | Cls: {avg_cls_loss:.4f} | Cons: {avg_cons_loss:.4f} | LR: {current_lr:.6f}")

        # Evaluation
        current_acc, current_nmi, current_ari, current_pur = None, None, None, None
        if (epoch + 1) % args.eval_interval == 0:
            acc, nmi, ari, pur = validate(model, test_loader, device, args.n_clusters)
            current_acc, current_nmi, current_ari, current_pur = acc, nmi, ari, pur
            print(f"==> Evaluation at Epoch {epoch+1}: ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, PUR={pur:.4f}")

            
            if acc > best_acc:
                best_acc = acc
                best_epoch = epoch + 1
                torch.save(model.state_dict(), f"dmvc_model_best_offset_{args.offset}.pth")
                print(f"   [SOTA] Model saved with ACC={best_acc:.4f}")

        # Log to CSV
        log_training_process(
            csv_log_path, 
            epoch + 1, 
            avg_loss, 
            avg_diff_loss, 
            avg_rec_loss, 
            avg_cls_loss, 
            current_lr, 
            acc=current_acc, 
            nmi=current_nmi, 
            ari=current_ari,
            pur=current_pur
        )
        
        # Record metrics history (use 0.0 if not evaluated this epoch)
        acc_history.append(current_acc if current_acc is not None else 0.0)
        nmi_history.append(current_nmi if current_nmi is not None else 0.0)
        ari_history.append(current_ari if current_ari is not None else 0.0)
        pur_history.append(current_pur if current_pur is not None else 0.0)

    print(f"Training finished. Best ACC was {best_acc:.4f} at Epoch {best_epoch}.")
    raw_losses = np.array(total_losses)
    
    # 2. 执行 Min-Max 归一化 (映射到 0~1 范围)
    loss_min = raw_losses.min()
    loss_max = raw_losses.max()
    
    # 防止除以零
    if loss_max - loss_min > 1e-8:
        normalized_losses = (raw_losses - loss_min) / (loss_max - loss_min)
    else:
        normalized_losses = np.zeros_like(raw_losses)
        
    print(f"Loss Integration Done. Min: {loss_min:.4f}, Max: {loss_max:.4f}")
    
    # 3. 保存 loss 数据以便后续绘图 (保存 raw 和 normalized)
    loss_save_path = f"loss_history_{args.model_version}_{os.path.basename(args.mat_path).replace('.mat', '')}.npy"
    loss_data_dict = {
        'epochs': np.arange(1, args.epochs + 1),
        'raw_total_loss': raw_losses,
        'normalized_total_loss': normalized_losses,
        'diff_losses': np.array(diff_losses),
        'rec_losses': np.array(rec_losses),
        'cls_losses': np.array(cls_losses),
        'acc_history': np.array(acc_history),
        'nmi_history': np.array(nmi_history),
        'ari_history': np.array(ari_history),
        'pur_history': np.array(pur_history),
    }
    np.save(loss_save_path, np.array(loss_data_dict))

    print(f"Saved normalized loss data to: {loss_save_path}")  
    
    print("Final Evaluation on Full Data using BEST model...")
    model.load_state_dict(torch.load(f"dmvc_model_best_offset_{args.offset}.pth"))
    
    full_loader, _ = get_dataloaders(args.mat_path, batch_size=args.batch_size, test_size=0.0)
    acc, nmi, ari, pur = validate(model, full_loader, device, args.n_clusters)
    print(f"FINAL RESULT (Best Model): ACC={acc:.4f}, NMI={nmi:.4f}, ARI={ari:.4f}, PUR={pur:.4f}")

    # --- t-SNE Visualization ---
    if args.plot_tsne:
        try:
            print("Generating t-SNE visualization...")
            if not os.path.exists("plots"):
                os.makedirs("plots")
            
            model.eval()
            all_fused = []
            all_z_cons = [] 
            all_logits = []
            all_labels = []

            with torch.no_grad():
                for views, labels in full_loader:
                    views = [v.to(device) for v in views]
                    
                    # 1. Fused Features (Concatenation of latents)
                    fused = model.get_fused_representation(views)
                    all_fused.append(fused.cpu())
                    
                    # 2. Get Transformer Outputs (z_cons)
                    # We need to replicate the forward pass logic partially to get z_cons.
                    # Assuming v7 structure or similar where we can access the transformer.
                    # Since get_fused_representation returns concatenated latents, we can perform the 
                    # transformer pass if the model has the 'transformer' attribute.
                    
                    if hasattr(model, 'transformer') and hasattr(model, 'encoders'):
                        # Encode views
                        latents = [enc(v) for enc, v in zip(model.encoders, views)]
                        
                        # Construct sequence [latents_1, latents_2, ...]
                        # For visualization, we might want to visualize the feature used for classification.
                        # In v7, classification is done on z_cons which comes from the transformer.
                        
                        # Let's extract features for view 0 as an example of z_cons, 
                        # or average them, or just use fused features.
                        # For v7, each view has a z_cons. We can average them or pick one.
                        # Here we simulate the sequence input for the first view's perspective (or just all views)
                        
                        # Prepare sequence: [B, V, D]
                        # We simply stack latents to simulate the sequence input to transformer
                        # Note: v7 logic for training creates specific sequences for each view (masking others potentially).
                        # But for clustering/inference, we often want the "global" consensus.
                        
                        sequence = torch.stack(latents, dim=1) # [B, V, D]
                        trans_out = model.transformer(sequence) # [B, V, D]
                        
                        # Average over views to get a single consensus vector per sample
                        z_cons_avg = trans_out.mean(dim=1) # [B, D]
                        all_z_cons.append(z_cons_avg.cpu())

                        # 3. Logits (specifically for lambda_cls=0 analysis)
                        if hasattr(model, 'classifiers') and model.num_views > 0:
                            view_logits = []
                            for i in range(model.num_views):
                                z_i = trans_out[:, i, :]
                                l_i = model.classifiers[i](z_i)
                                view_logits.append(l_i)
                            
                            # Average logits across views
                            avg_logits = torch.stack(view_logits).mean(dim=0)
                            all_logits.append(avg_logits.cpu())
                    
                    all_labels.append(labels)
            
            all_labels = torch.cat(all_labels, dim=0).numpy()
            
            # Plot Fused Features
            if all_fused:
                all_fused = torch.cat(all_fused, dim=0).numpy()
                plot_tsne(all_fused, all_labels, f"plots/tsne_fused_{args.model_version}_acc{acc:.3f}_2.png", title=f"t-SNE of Fused Features (ACC={acc:.3f})")

            # Plot Transformer Consensus Features
            if all_z_cons:
                all_z_cons = torch.cat(all_z_cons, dim=0).numpy()
                plot_tsne(all_z_cons, all_labels, f"plots/tsne_cons_{args.model_version}_acc{acc:.3f}_2.png", title=f"t-SNE of Consensus Features (ACC={acc:.3f})")
            
            # Plot Predicted Logits
            if all_logits:
                all_logits_arr = torch.cat(all_logits, dim=0).numpy()
                plot_tsne(all_logits_arr, all_labels, f"plots/tsne_logits_{args.model_version}_acc{acc:.3f}_2.png", title=f"t-SNE of Predicted Logits (ACC={acc:.3f})")

            print("t-SNE visualization done.")
        except Exception as e:
            print(f"Error during t-SNE visualization: {e}")
            import traceback
            traceback.print_exc()
    # if args.plot_tsne:
    #     try:
    #         print("Generating t-SNE visualization...")
    #         if not os.path.exists("plots"):
    #             os.makedirs("plots")
            
    #         # Temporarily set lambda_cls to 0 as requested for this visualization context
    #         old_lambda_cls = args.lambda_cls
    #         args.lambda_cls = 0
            
    #         model.eval()
    #         all_fused = []
    #         all_z_cons = [] 
    #         all_labels = []

    #         with torch.no_grad():
    #             for views, labels in full_loader:
    #                 views = [v.to(device) for v in views]
                    
    #                 # 1. Fused Features (Concatenation of latents)
    #                 fused = model.get_fused_representation(views)
    #                 all_fused.append(fused.cpu())
                    
    #                 # 2. Get Transformer Outputs (z_cons)
    #                 # We need to replicate the forward pass logic partially to get z_cons.
    #                 if hasattr(model, 'transformer') and hasattr(model, 'encoders'):
    #                     # Encode views
    #                     latents = [enc(v) for enc, v in zip(model.encoders, views)]
                        
    #                     sequence = torch.stack(latents, dim=1) # [B, V, D]
    #                     trans_out = model.transformer(sequence) # [B, V, D]
                        
    #                     # Average over views to get a single consensus vector per sample
    #                     z_cons_avg = trans_out.mean(dim=1) # [B, D]
    #                     all_z_cons.append(z_cons_avg.cpu())
                    
    #                 all_labels.append(labels)
            
    #         all_labels = torch.cat(all_labels, dim=0).numpy()
            
    #         # Plot Fused Features
    #         if all_fused:
    #             all_fused = torch.cat(all_fused, dim=0).numpy()
    #             plot_tsne(all_fused, all_labels, f"plots/tsne_fused_{args.model_version}_acc{acc:.3f}.png", title=f"t-SNE of Fused Features (ACC={acc:.3f})")

    #         # Plot Transformer Consensus Features
    #         if all_z_cons:
    #             all_z_cons = torch.cat(all_z_cons, dim=0).numpy()
    #             plot_tsne(all_z_cons, all_labels, f"plots/tsne_cons_{args.model_version}_acc{acc:.3f}.png", title=f"t-SNE of Consensus Features (ACC={acc:.3f})")
            
    #         # Restore lambda_cls
    #         args.lambda_cls = old_lambda_cls
    #         print("t-SNE visualization done.")
    #     except Exception as e:
    #         print(f"Error during t-SNE visualization: {e}")
    #         import traceback
    #         traceback.print_exc()

    # Log experiment summary
    try:
        log_experiment_summary(
            args.summary_csv_path, 
            args, 
            best_acc, 
            nmi, 
            ari, 
            pur,
            best_epoch  # Passed here, corresponding to definition
        )
    except Exception as e:
        print(f"Warning: Failed to log experiment summary: {e}")

    return acc, nmi, ari, pur


def validate(model, dataloader, device, n_clusters):
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for views, labels in dataloader:
            views = [v.to(device, non_blocking=True) for v in views]
            features = model.get_fused_representation(views)
            all_features.append(features)
            all_labels.append(labels)
            
    # all_features = torch.cat(all_features, dim=0).numpy()
    # all_labels = torch.cat(all_labels, dim=0).numpy()
    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    acc, nmi, ari, pur, _ = evaluate_clustering(all_features, all_labels, n_clusters)
    return acc, nmi, ari, pur

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    dataset ='Hdigit'
    parser.add_argument("--mat_path", type=str, default=f"/dataset/{dataset}.mat")
    parser.add_argument("--summary_csv_path", type=str, default="/result/experiment_summary.csv")
    parser.add_argument("--model_version", type=str, default="v2", choices=["v2", "v6", "v7"], help="Model version: v2, v6, v7")
    
    # basic training params
    parser.add_argument("--batch_size", type=int, default=1024) 
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--n_clusters", type=int, default=10)
    
    # layer params
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--enc_hidden_dim", type=int, default=512)
    parser.add_argument("--diff_hidden_dim", type=int, default=1024)
    parser.add_argument("--time_emb_dim", type=int, default=64)
    parser.add_argument("--cls_hidden_dim", type=int, default=256, help="Classifier hidden dimension")
    
    # DiT params
    parser.add_argument("--backbone", type=str, default="mlp", choices=["dit", "mlp"], help="Diffusion backbone")
    parser.add_argument("--dit_depth", type=int, default=4, help="DiT depth")
    parser.add_argument("--dit_heads", type=int, default=4, help="DiT number of heads")
    parser.add_argument("--dit_hidden_dim", type=int, default=256, help="DiT hidden dimension")


    # tricks
    parser.add_argument(
        "--activation", 
        type=str, 
        default="mpsilu", 
        choices=["relu", "gelu", "silu", "mpsilu"],
        help="Choose activation function"
    )
    parser.add_argument(
        "--norm_type", 
        type=str, 
        default="layernorm",
        choices=["batchnorm", "layernorm", "none"],
        help="Choose normalization type: batchnorm, layernorm, none"
    )
    
    # clustering loss params
    parser.add_argument("--lambda_cls", type=float, default=0.01, help="Weight for clustering loss")
    parser.add_argument("--lambda_rec", type=float, default=1, help="Weight for reconstruction loss")
    parser.add_argument("--lambda_diff", type=float, default=0.01
                        , help="Weight for diffusion loss")
    parser.add_argument("--lambda_cons", type=float, default=0.5, help="Weight for consistency loss")
    parser.add_argument("--cls_start_epoch", type=int, default=0, help="Epoch to start calculating clustering loss")
    parser.add_argument("--offset", type=float, default=0.2, help="Offset for noise")

    # new: diffusion choices
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"], help="Diffusion beta schedule type")
    parser.add_argument("--use_offset", action="store_true", help="Enable offset noise")
    
    # visualization
    parser.add_argument("--plot_tsne", action="store_true", help="Plot t-SNE reduction of features after training")
    
    # new: grid search flag
    parser.add_argument("--grid_search", action="store_true", help="Run grid search for offset")
    parser.add_argument("--weight_search", action="store_true", help="Run grid search for loss weights")
    parser.add_argument("--seed_search", action="store_true", help="Run grid search for random seeds from 1 to 100")
    parser.add_argument("--condition_search", action="store_true", help="Run search for number of condition views")
    parser.add_argument("--n_condition_views", type=int, default=1, help="Number of other views to use as condition (v7 only)")

    args = parser.parse_args()

    if args.weight_search:
        print("Starting Grid Search for Loss Weights...")
        # Define the search space
        lambda_recs = [0.01, 0.1, 1.0, 10.0, 100.0]
        lambda_diffs = [0.01, 0.1, 1.0, 10.0, 100.0]
        lambda_conss = [0.01, 0.1, 1.0, 10.0, 100.0]
        lambda_clss = [0.01, 0.1, 1.0, 10.0, 100.0]

        best_overall_acc = 0.0
        best_params = {}
        results = []

        import itertools
        # Create all combinations
        combinations = list(itertools.product(lambda_recs, lambda_diffs, lambda_conss, lambda_clss))
        print(f"Total combinations to test: {len(combinations)}")
        
        for i, (l_rec, l_diff, l_cons, l_cls) in enumerate(combinations):
            print(f"\n>>> [{i+1}/{len(combinations)}] Testing weights: Rec={l_rec}, Diff={l_diff}, Cons={l_cons}, Cls={l_cls}")
            
            # Update args for this run
            args.lambda_rec = l_rec
            args.lambda_diff = l_diff
            args.lambda_cons = l_cons
            args.lambda_cls = l_cls
            
            # Run training
            acc, nmi, ari, pur = train(args)
            
            res = {
                'weights': (l_rec, l_diff, l_cons, l_cls),
                'ACC': acc, 'NMI': nmi, 'ARI': ari, 'PUR': pur
            }
            results.append(res)
            
            if acc > best_overall_acc:
                best_overall_acc = acc
                best_params = res
                print(f"   [NEW BEST] ACC={acc:.4f} with weights Rec={l_rec}, Diff={l_diff}, Cons={l_cons}, Cls={l_cls}")

        print("\n" + "="*50)
        print("WEIGHT SEARCH RESULTS")
        print("="*50)
        # Sort results by ACC descending
        results.sort(key=lambda x: x['ACC'], reverse=True)
        
        # Save results to user specified CSV
        try:
            print(f"Saving all results to {args.summary_csv_path}...")
            with open(args.summary_csv_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                header = ['Rank', 'Lambda_Rec', 'Lambda_Diff', 'Lambda_Cons', 'Lambda_Cls', 'ACC', 'NMI', 'ARI', 'PUR']
                writer.writerow(header)
                
                for idx, res in enumerate(results):
                    w = res['weights']
                    writer.writerow([
                        idx + 1, 
                        w[0], w[1], w[2], w[3], 
                        f"{res['ACC']:.4f}", f"{res['NMI']:.4f}", f"{res['ARI']:.4f}", f"{res['PUR']:.4f}"
                    ])
            print("Done saving CSV.")
        except Exception as e:
            print(f"Error saving CSV: {e}")

        for idx, res in enumerate(results[:10]): # Show top 10
            w = res['weights']
            print(f"{idx+1}. Rec={w[0]}, Diff={w[1]}, Cons={w[2]}, Cls={w[3]} => ACC={res['ACC']:.4f}, NMI={res['NMI']:.4f}")
            
        print(f"\nBest Weights: Rec={best_params['weights'][0]}, Diff={best_params['weights'][1]}, Cons={best_params['weights'][2]}, Cls={best_params['weights'][3]}")
        print(f"Best ACC={best_overall_acc:.4f}")
        print("="*50)

    elif args.seed_search:
        print("Starting Grid Search for Random Seeds (1 to 50)...")
        seeds = list(range(1, 50))  # Seeds from 1 to 59
        best_overall_acc = 0.0
        best_seed = 1
        results = {}

        for seed in seeds:
            print(f"\n>>> Testing seed = {seed}")
            # Update args for this run
            args.seed = seed
            
            # Run training
            acc, nmi, ari, pur = train(args)
            results[seed] = {'ACC': acc, 'NMI': nmi, 'ARI': ari, 'PUR': pur}
            
            if acc > best_overall_acc:
                best_overall_acc = acc
                best_seed = seed
        
        print("\n" + "="*50)
        print("SEED SEARCH RESULTS")
        print("="*50)
        # Sort results by ACC descending and show top 10
        sorted_results = sorted(results.items(), key=lambda x: x[1]['ACC'], reverse=True)
        for idx, (seed, res) in enumerate(sorted_results[:10]):
            print(f"{idx+1}. Seed {seed}: ACC={res['ACC']:.4f}, NMI={res['NMI']:.4f}, ARI={res['ARI']:.4f}, PUR={res['PUR']:.4f}")
        print(f"\nBest Seed: {best_seed} with ACC={best_overall_acc:.4f}")
        print("="*50)

    elif args.condition_search:
        print("Starting Search for Condition Views (1 to 3)...")
        # Define search space: 1, 2, 3
        k_list = [1, 2, 3] 
        best_overall_acc = 0.0
        best_k = 1
        results = {}

        # Force model version to v7 for this search
        args.model_version = "v7"

        for k in k_list:
            print(f"\n>>> Testing n_condition_views = {k}")
            args.n_condition_views = k
            
            # Run training
            acc, nmi, ari, pur = train(args)
            results[k] = {'ACC': acc, 'NMI': nmi, 'ARI': ari, 'PUR': pur}
            
            if acc > best_overall_acc:
                best_overall_acc = acc
                best_k = k
        
        print("\n" + "="*50)
        print("CONDITION VIEW SEARCH RESULTS")
        print("="*50)
        for k, res in results.items():
            print(f"K={k}: ACC={res['ACC']:.4f}, NMI={res['NMI']:.4f}, ARI={res['ARI']:.4f}, PUR={res['PUR']:.4f}")
        print(f"\nBest K: {best_k} with ACC={best_overall_acc:.4f}")
        print("="*50)

    elif args.grid_search:
        print("Starting Grid Search for Offset Noise...")
        offsets = [0.05, 0.1, 0.15, 0.2]
        best_overall_acc = 0.0
        best_offset = 0.0
        results = {}

        for off in offsets:
            print(f"\n>>> Testing offset = {off}")
            # Update args for this run
            args.offset = off
            args.use_offset = True
            
            # Run training
            acc, nmi, ari, pur = train(args)
            results[off] = {'ACC': acc, 'NMI': nmi, 'ARI': ari, 'PUR': pur}
            
            if acc > best_overall_acc:
                best_overall_acc = acc
                best_offset = off
        
        print("\n" + "="*50)
        print("GRID SEARCH RESULTS")
        print("="*50)
        for off, res in results.items():
            print(f"Offset {off}: ACC={res['ACC']:.4f}, NMI={res['NMI']:.4f}, ARI={res['ARI']:.4f}, PUR={res['PUR']:.4f}")
        print(f"\nBest Offset: {best_offset} with ACC={best_overall_acc:.4f}")
        print("="*50)
    else:
        train(args)
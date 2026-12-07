import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from tqdm import tqdm

from .models import AFPNNet, ConditionalAE
from .utils import compute_mnn_pairs, create_optimized_hard_triplets

used_device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
RESULTS_DIR = os.getcwd()


def train_afpn_net_fused_innovation(adata, hidden_dims=[512, 32], n_epochs=500, lr=0.001, key_added='AFPNNet', gradient_clipping=5, weight_decay=0.0001, margin=0.5, adversarial_weight=0.005, adversarial_start_fraction=0.8, verbose=False, random_seed=666, device=used_device):
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    edgeList = adata.uns['edgeList']
    edge_index = torch.LongTensor(np.array([edgeList[0], edgeList[1]]))
    edge_weight = torch.tensor(adata.uns['edge_weight'], dtype=torch.float32)
    x = adata.X.todense() if sp.issparse(adata.X) else adata.X
    data = Data(edge_index=edge_index, edge_weight=edge_weight, x=torch.FloatTensor(x)).to(device)
    in_dim = data.x.shape[1]
    hidden_dim = hidden_dims[0]
    out_dim = hidden_dims[1]
    model = AFPNNet(hidden_dims=[in_dim, hidden_dim, out_dim], dropout=0).to(device)
    trainable_parameters = list(model.encoder.parameters()) + list(model.decoder.parameters())
    optimizer = torch.optim.Adam(trainable_parameters, lr=lr, weight_decay=weight_decay)
    discriminator_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=0.0001, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    training_log = []
    if verbose:
        print(f'Fused Model architecture: {in_dim} -> {hidden_dim} -> {out_dim}')
        print(f'Data shape: {data.x.shape}, Edge shape: {data.edge_index.shape}')
    print('Pretrain with AFPN-Net...')
    for epoch in tqdm(range(0, 300)):
        model.train()
        optimizer.zero_grad()
        out, z, _ = model(data.x, data.edge_index, data.edge_weight, apply_mask=True)
        loss = F.mse_loss(data.x, out)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters, gradient_clipping)
        optimizer.step()
        training_log.append({'epoch': epoch, 'stage': 'pretrain', 'total_loss': loss.item(), 'reconstruction_loss': loss.item(), 'triplet_loss': 0.0, 'discriminator_loss': 0.0, 'adversarial_loss': 0.0, 'triplet_count': 0})
        if verbose and epoch % 100 == 0:
            print(f'Epoch {epoch}, Pretrain Loss: {loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        _, z, _ = model(data.x, data.edge_index, data.edge_weight)
    adata.obsm['AFPNNet'] = z.cpu().detach().numpy()
    print('Train with AFPN-Net + Fused Innovations...')
    anchor_ind, positive_ind, negative_ind = ([], [], [])
    current_n_clusters = 30
    for epoch in tqdm(range(300, n_epochs)):
        if (epoch - 300) % 80 == 0:
            model.eval()
            with torch.no_grad():
                _, z_for_mining, _ = model(data.x, data.edge_index, data.edge_weight)
            adata.obsm['AFPNNet'] = z_for_mining.cpu().numpy()
            embeddings = adata.obsm['AFPNNet']
            if verbose:
               print(f'\nEpoch {epoch}: Fused-Innovation Triplet Mining...')
            anchor_ind, positive_ind, negative_ind, optimal_clusters = create_optimized_hard_triplets(embeddings, epoch - 300, n_epochs - 300, random_state=random_seed + epoch, verbose=verbose)
            current_n_clusters = optimal_clusters
        model.train()
        main_progress = (epoch - 300) / max(1, n_epochs - 301)
        adversarial_active = adversarial_weight > 0 and main_progress >= adversarial_start_fraction
        if adversarial_active:
            for parameter in model.discriminator.parameters():
                parameter.requires_grad_(True)
            discriminator_optimizer.zero_grad()
            with torch.no_grad():
                clean_z = model.encoder(data.x, data.edge_index, data.edge_weight)
                masked_x, _ = model.mask_by_nodes_(data.x, model.mask_rate)
                masked_z = model.encoder(masked_x, data.edge_index, data.edge_weight)
            real_logits = model.discriminator(clean_z.detach())
            fake_logits = model.discriminator(masked_z.detach())
            discriminator_loss = 0.5 * (bce(real_logits, torch.ones_like(real_logits)) + bce(fake_logits, torch.zeros_like(fake_logits)))
            discriminator_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), gradient_clipping)
            discriminator_optimizer.step()
        else:
            discriminator_loss = torch.zeros((), device=device)
        for parameter in model.discriminator.parameters():
            parameter.requires_grad_(False)
        optimizer.zero_grad()
        out, z, disc_out = model(data.x, data.edge_index, data.edge_weight, apply_mask=True)
        mse_loss = F.mse_loss(data.x, out)
        if len(anchor_ind) > 0:
            anchor_arr = z[anchor_ind, :]
            positive_arr = z[positive_ind, :]
            negative_arr = z[negative_ind, :]
            triplet_loss_fn = torch.nn.TripletMarginLoss(margin=margin, p=2, reduction='mean')
            triplet_loss = triplet_loss_fn(anchor_arr, positive_arr, negative_arr)
        else:
            triplet_loss = torch.zeros((), device=device)
        adversarial_loss = bce(disc_out, torch.ones_like(disc_out)) if adversarial_active else torch.zeros((), device=device)
        loss = 0.65 * mse_loss + 1.1 * triplet_loss + adversarial_weight * adversarial_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters, gradient_clipping)
        optimizer.step()
        training_log.append({'epoch': epoch, 'stage': 'main', 'total_loss': loss.item(), 'reconstruction_loss': mse_loss.item(), 'triplet_loss': triplet_loss.item(), 'discriminator_loss': discriminator_loss.item(), 'adversarial_loss': adversarial_loss.item(), 'triplet_count': len(anchor_ind)})
        if verbose and (epoch - 300) % 40 == 0:
            print(f'Epoch {epoch}: loss={loss.item():.4f} triplet={triplet_loss.item():.4f} discriminator={discriminator_loss.item():.4f} adversarial={adversarial_loss.item():.4f}', flush=True)
    model.eval()
    with torch.no_grad():
        _, z, _ = model(data.x, data.edge_index, data.edge_weight)
    adata.obsm[key_added] = z.cpu().detach().numpy()
    pd.DataFrame(training_log).to_csv(os.path.join(RESULTS_DIR, 'afpn_training_log.csv'), index=False)
    if verbose:
        print(f'融合创新训练完成，最终聚类数: {current_n_clusters}')
    return adata


def train_conditional_ae_on_embedding(adata, key_in='AFPNNet', key_out='AFPNNet_CAE', batch_key='batch_name', latent_dim=32, batch_emb_dim=8, hidden_dim=64, n_epochs=200, lr=0.001, weight_decay=0.0001, k_neighbors=15, mnn_k=5, lambda_triplet=1.0, lambda_neigh=0.5, margin=0.5, residual_scale=0.05, device=used_device, verbose=True):
    X = adata.obsm[key_in].astype(np.float32)
    N, D = X.shape
    batch_cat = adata.obs[batch_key].astype('category')
    batch_codes = batch_cat.cat.codes.values
    num_batches = len(batch_cat.cat.categories)
    if verbose:
        print(f'Conditional AE on embedding: N={N}, D={D}, num_batches={num_batches}')
    nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, metric='euclidean')
    nn_model.fit(X)
    dist, idx = nn_model.kneighbors(X)
    neighbor_indices = idx[:, 1:]
    neighbor_distances = dist[:, 1:]
    neighbor_indices_t = torch.tensor(neighbor_indices, dtype=torch.long, device=device)
    neighbor_distances_t = torch.tensor(neighbor_distances, dtype=torch.float32, device=device)
    anchor_idx_np, pos_idx_np = compute_mnn_pairs(X, batch_codes, k=mnn_k, max_pairs=5000, verbose=verbose)
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    batch_t = torch.tensor(batch_codes, dtype=torch.long, device=device)
    cae = ConditionalAE(in_dim=D, num_batches=num_batches, batch_emb_dim=batch_emb_dim, latent_dim=latent_dim, hidden_dim=hidden_dim, residual_scale=residual_scale).to(device)
    optim = torch.optim.Adam(cae.parameters(), lr=lr, weight_decay=weight_decay)
    triplet_loss_fn = nn.TripletMarginLoss(margin=margin, p=2, reduction='mean')
    cae_training_log = []
    for epoch in range(n_epochs):
        cae.train()
        optim.zero_grad()
        x_hat, z = cae(X_t, batch_t)
        recon_loss = F.mse_loss(x_hat, X_t)
        anchors_z = z.unsqueeze(1)
        neighbors_z = z[neighbor_indices_t]
        latent_distances = torch.norm(anchors_z - neighbors_z, dim=2)
        neigh_loss = ((latent_distances - neighbor_distances_t) ** 2).mean()
        if len(anchor_idx_np) > 0:
            neg_idx_np = []
            for a in anchor_idx_np:
                b = batch_codes[a]
                cand = np.where(batch_codes != b)[0]
                neg_idx_np.append(np.random.choice(cand))
            neg_idx_np = np.array(neg_idx_np, dtype=int)
            anchor_idx_t = torch.tensor(anchor_idx_np, dtype=torch.long, device=device)
            pos_idx_t = torch.tensor(pos_idx_np, dtype=torch.long, device=device)
            neg_idx_t = torch.tensor(neg_idx_np, dtype=torch.long, device=device)
            z_anchor = z[anchor_idx_t]
            z_pos = z[pos_idx_t]
            z_neg = z[neg_idx_t]
            triplet_loss = triplet_loss_fn(z_anchor, z_pos, z_neg)
        else:
            triplet_loss = torch.tensor(0.0, device=device)
        loss = recon_loss + lambda_neigh * neigh_loss + lambda_triplet * triplet_loss
        loss.backward()
        optim.step()
        cae_training_log.append({'epoch': epoch, 'total_loss': loss.item(), 'reconstruction_loss': recon_loss.item(), 'neighborhood_loss': neigh_loss.item(), 'triplet_loss': triplet_loss.item(), 'mnn_pairs': len(anchor_idx_np)})
        if verbose and (epoch % 50 == 0 or epoch == n_epochs - 1):
            print(f'CAE Epoch {epoch:03d}:  loss={loss.item():.4f}, recon={recon_loss.item():.4f}, neigh={neigh_loss.item():.4f}, triplet={triplet_loss.item():.4f}')
    cae.eval()
    with torch.no_grad():
        _, z_final = cae(X_t, batch_t)
    adata.obsm[key_out] = z_final.cpu().numpy()
    pd.DataFrame(cae_training_log).to_csv(os.path.join(RESULTS_DIR, 'cae_training_log.csv'), index=False)
    if verbose:
      print(f'Conditional autoencoder training completed. Output shape: {adata.obsm[key_out].shape}')
    return adata

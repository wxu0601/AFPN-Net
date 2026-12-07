import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def build_enhanced_fused_adjacency_matrix(adata_concat, adj_list, graph_mode='intersection', expression_space='umap', umap_components=12, umap_neighbors=8, umap_seed=42, expression_neighbors=15, similarity_threshold=0.3, gnn_weight_temperature=0.05, verbose=False):
    if graph_mode not in {'intersection', 'union', 'spatial_only'}:
        raise ValueError(f'Unknown graph mode: {graph_mode}')
    adj_spatial = sp.block_diag(adj_list, format='csr').astype(np.float32)
    adj_spatial.setdiag(0)
    adj_spatial.eliminate_zeros()
    sc.pp.pca(adata_concat, n_comps=50, random_state=42)
    if expression_space == 'umap':
        sc.pp.neighbors(adata_concat, n_neighbors=umap_neighbors, use_rep='X_pca', random_state=umap_seed)
        sc.tl.umap(adata_concat, n_components=umap_components, random_state=umap_seed)
        expression_rep = np.asarray(adata_concat.obsm['X_umap'], dtype=np.float32)
    elif expression_space == 'pca':
        expression_rep = np.asarray(adata_concat.obsm['X_pca'], dtype=np.float32)
    elif expression_space == 'raw':
        expression_rep = np.asarray(adata_concat.X.toarray() if sp.issparse(adata_concat.X) else adata_concat.X, dtype=np.float32)
    else:
        raise ValueError(f'Unknown expression space: {expression_space}')
    expression_rep = expression_rep - expression_rep.mean(axis=0, keepdims=True)
    nbrs = NearestNeighbors(n_neighbors=expression_neighbors, metric='cosine').fit(expression_rep)
    distances, indices = nbrs.kneighbors()
    rows, cols, values = ([], [], [])
    for i in range(adata_concat.n_obs):
        for j, distance in zip(indices[i], distances[i]):
            similarity = 1.0 - float(distance)
            if i != j and similarity > similarity_threshold:
                rows.append(i)
                cols.append(int(j))
                values.append(similarity)
    expression_all = sp.csr_matrix((values, (rows, cols)), shape=adj_spatial.shape, dtype=np.float32)
    spatial_binary = adj_spatial.astype(bool).astype(np.float32)
    expression_binary = expression_all.astype(bool).astype(np.float32)
    spatial_counts = np.asarray(spatial_binary.sum(axis=1)).ravel()
    expression_counts = np.asarray(expression_binary.sum(axis=1)).ravel()
    common_counts = np.asarray(spatial_binary.multiply(expression_binary).sum(axis=1)).ravel()
    denominator = np.minimum(spatial_counts, expression_counts)
    alpha = np.full(adata_concat.n_obs, 0.5, dtype=np.float32)
    valid = denominator > 0
    alpha[valid] = common_counts[valid] / denominator[valid]
    alpha = np.clip(alpha, 0.2, 0.8)
    expression = expression_all.multiply(spatial_binary).tocsr() if graph_mode == 'intersection' else expression_all
    if graph_mode == 'spatial_only':
        fused = adj_spatial.copy()
    else:
        fused = sp.diags(alpha).dot(adj_spatial) + sp.diags(1.0 - alpha).dot(expression)
        fused = ((fused + fused.T) * 0.5).tocsr()
        fused.eliminate_zeros()
    coo = fused.tocoo()
    edge_weight = 1.0 + gnn_weight_temperature * (coo.data.astype(np.float32) - 1.0)
    adata_concat.uns['edgeList'] = (coo.row.astype(np.int64), coo.col.astype(np.int64))
    adata_concat.uns['edge_weight'] = edge_weight.astype(np.float32)
    adata_concat.uns['graph_info'] = {'graph_mode': graph_mode, 'expression_space': expression_space, 'spatial_edges': int(adj_spatial.nnz), 'expression_edges_unfiltered': int(expression_all.nnz), 'expression_edges_used': int(expression.nnz) if graph_mode != 'spatial_only' else 0, 'gnn_edges': int(coo.nnz), 'alpha_mean': float(alpha.mean()), 'alpha_min': float(alpha.min()), 'alpha_max': float(alpha.max()), 'alpha_unique_values': int(np.unique(alpha).size), 'edge_weight_min': float(edge_weight.min()), 'edge_weight_max': float(edge_weight.max()), 'gnn_weight_temperature': float(gnn_weight_temperature)}
    if verbose:
        print('Graph info:', json.dumps(adata_concat.uns['graph_info'], ensure_ascii=False), flush=True)
    return fused


def create_optimized_hard_triplets(embeddings, epoch, max_epochs, random_state=42, verbose=False):
    if verbose:
       print(f'Optimized Hard Triplet Mining (Epoch {epoch})')
    progress = epoch / max_epochs
    n_samples = len(embeddings)
    scales = [max(12, n_samples // 800), max(22, n_samples // 500), max(35, n_samples // 300)]
    if progress < 0.3:
        weights = [0.5, 0.3, 0.2]
    elif progress < 0.7:
        weights = [0.3, 0.4, 0.3]
    else:
        weights = [0.2, 0.3, 0.5]
    all_anchors, all_positives, all_negatives = ([], [], [])
    for scale_idx, (n_clusters, weight) in enumerate(zip(scales, weights)):
        if weight < 0.1:
            continue
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state + scale_idx, n_init=10, max_iter=100)
        labels = kmeans.fit_predict(embeddings)
        quality = _evaluate_clustering_quality(embeddings, labels)
        target_triplets = int(2000 * weight * np.clip(quality, 0.7, 1.3))
        anchors, positives, negatives = _generate_quality_triplets(embeddings, labels, n_clusters, target_triplets, progress, verbose and scale_idx == 0)
        all_anchors.extend(anchors)
        all_positives.extend(positives)
        all_negatives.extend(negatives)
    if len(all_anchors) > 6000:
        indices = np.random.choice(len(all_anchors), 6000, replace=False)
        all_anchors = [all_anchors[i] for i in indices]
        all_positives = [all_positives[i] for i in indices]
        all_negatives = [all_negatives[i] for i in indices]
    final_n_clusters = int(np.average(scales, weights=weights))
    return (np.array(all_anchors), np.array(all_positives), np.array(all_negatives), final_n_clusters)


def _evaluate_clustering_quality(embeddings, labels):
    try:
        from sklearn.metrics import silhouette_score
        if len(np.unique(labels)) > 1:
            return max(0.5, silhouette_score(embeddings, labels) + 0.5)
        else:
            return 1.0
    except Exception:
        return 1.0


def _generate_quality_triplets(embeddings, labels, n_clusters, target_triplets, progress, verbose):
    cluster_to_indices = {}
    for idx, label in enumerate(labels):
        cluster_to_indices.setdefault(label, []).append(idx)
    valid_clusters = {k: v for k, v in cluster_to_indices.items() if len(v) >= 3}
    if len(valid_clusters) < 2:
        return ([], [], [])
    anchors, positives, negatives = ([], [], [])
    cluster_centers = {cid: np.mean(embeddings[idxs], axis=0) for cid, idxs in valid_clusters.items()}
    triplets_per_cluster = max(1, target_triplets // len(valid_clusters))
    for cluster_id, cluster_nodes in valid_clusters.items():
        cluster_nodes = np.array(cluster_nodes)
        cluster_center = cluster_centers[cluster_id]
        distances_to_center = np.linalg.norm(embeddings[cluster_nodes] - cluster_center, axis=1)
        sorted_indices = np.argsort(distances_to_center)
        mid_start = len(sorted_indices) // 4
        mid_end = 3 * len(sorted_indices) // 4
        anchor_pool = cluster_nodes[sorted_indices[mid_start:mid_end]]
        num_anchors = min(triplets_per_cluster, len(anchor_pool), 100)
        if num_anchors < 1:
            continue
        if len(anchor_pool) > num_anchors:
            anchor_candidates = np.random.choice(anchor_pool, num_anchors, replace=False)
        else:
            anchor_candidates = anchor_pool
        other_clusters = [k for k in valid_clusters.keys() if k != cluster_id]
        if not other_clusters:
            continue
        for anchor in anchor_candidates:
            pos_candidates = cluster_nodes[cluster_nodes != anchor]
            if len(pos_candidates) == 0:
                continue
            anchor_emb = embeddings[anchor]
            pos_sim = np.dot(embeddings[pos_candidates], anchor_emb) / (np.linalg.norm(embeddings[pos_candidates], axis=1) * np.linalg.norm(anchor_emb) + 1e-08)
            best_pos_idx = np.argmax(pos_sim)
            positive = pos_candidates[best_pos_idx]
            negative = _select_intelligent_hard_negative(embeddings, anchor, other_clusters, valid_clusters, cluster_centers, cluster_id, progress)
            if negative is not None:
                anchors.append(anchor)
                positives.append(positive)
                negatives.append(negative)
    return (anchors, positives, negatives)


def _select_intelligent_hard_negative(embeddings, anchor, other_clusters, cluster_to_indices, cluster_centers, anchor_cluster_id, progress):
    anchor_emb = embeddings[anchor]
    neg_candidates = []
    for cluster_id in other_clusters:
        neg_candidates.extend(cluster_to_indices[cluster_id])
    if len(neg_candidates) == 0:
        return None
    neg_candidates = np.array(neg_candidates)
    neg_embeddings = embeddings[neg_candidates]
    similarities = np.dot(neg_embeddings, anchor_emb) / (np.linalg.norm(neg_embeddings, axis=1) * np.linalg.norm(anchor_emb) + 1e-08)
    sorted_indices = np.argsort(similarities)
    if progress < 0.4:
        start_idx = len(sorted_indices) // 5
        end_idx = 2 * len(sorted_indices) // 5
    elif progress < 0.8:
        start_idx = 2 * len(sorted_indices) // 5
        end_idx = 3 * len(sorted_indices) // 5
    else:
        start_idx = 3 * len(sorted_indices) // 5
        end_idx = 4 * len(sorted_indices) // 5
    if start_idx >= end_idx:
        selected_idx = len(sorted_indices) // 2
    else:
        selected_idx = sorted_indices[np.random.choice(range(start_idx, end_idx))]
    return neg_candidates[selected_idx]


def Cal_Spatial_Net(adata, rad_cutoff=150):
    assert 'spatial' in adata.obsm.keys()
    coor = pd.DataFrame(adata.obsm['spatial'])
    coor.index = adata.obs.index
    coor.columns = ['imagerow', 'imagecol']
    nbrs = NearestNeighbors(radius=rad_cutoff).fit(coor)
    distances, indices = nbrs.radius_neighbors(coor, return_distance=True)
    KNN_list = []
    for it in range(indices.shape[0]):
        KNN_list.append(pd.DataFrame(zip([it] * indices[it].shape[0], indices[it], distances[it])))
    KNN_df = pd.concat(KNN_list)
    KNN_df.columns = ['Cell1', 'Cell2', 'Distance']
    KNN_df = KNN_df.loc[KNN_df['Distance'] > 0]
    id_cell_trans = dict(zip(range(coor.shape[0]), coor.index))
    KNN_df['Cell1'] = KNN_df['Cell1'].map(id_cell_trans)
    KNN_df['Cell2'] = KNN_df['Cell2'].map(id_cell_trans)
    adj = sp.coo_matrix((np.ones(KNN_df.shape[0]), (KNN_df['Cell1'].map(dict(zip(coor.index, range(coor.shape[0])))), KNN_df['Cell2'].map(dict(zip(coor.index, range(coor.shape[0])))))), shape=(coor.shape[0], coor.shape[0]))
    adj = adj + adj.T
    adj.data = np.ones_like(adj.data)
    adata.uns['adj'] = adj


def mclust_R(adata, num_cluster, used_obsm='AFPNNet', random_seed=2020):
    try:
        import rpy2.robjects as robjects
        import rpy2.robjects.numpy2ri
        rpy2.robjects.numpy2ri.activate()
        robjects.r.library('mclust')
        r_random_seed = robjects.r['set.seed']
        r_random_seed(random_seed)
        rmclust = robjects.r['Mclust']
        res = rmclust(adata.obsm[used_obsm], num_cluster, 'EEE')
        mclust_res = np.array(res[-2])
        adata.obs['mclust'] = mclust_res
        adata.obs['mclust'] = adata.obs['mclust'].astype('int').astype('category')
        return adata
    except Exception as e:
        raise RuntimeError('R mclust failed; refusing to change the evaluation method') from e


def match_cluster_labels(true_labels, pred_labels):
    try:
        from scipy.optimize import linear_sum_assignment
        from sklearn.metrics import confusion_matrix
        true_labels_int = pd.Categorical(true_labels).codes
        pred_labels_int = pd.Categorical(pred_labels).codes
        cm = confusion_matrix(true_labels_int, pred_labels_int)
        row_ind, col_ind = linear_sum_assignment(-cm)
        mapping = dict(zip(col_ind, row_ind))
        matched_labels = [mapping.get(label, label) for label in pred_labels_int]
        unique_true = pd.Categorical(true_labels).categories
        matched_labels = [unique_true[label] if label < len(unique_true) else f'cluster_{label}' for label in matched_labels]
        return matched_labels
    except Exception:
        return pred_labels


def compute_mnn_pairs(X, batch_codes, k=5, max_pairs=5000, verbose=False):
    unique_batches = np.unique(batch_codes)
    pairs = []
    for i, b1 in enumerate(unique_batches):
        for b2 in unique_batches[i + 1:]:
            idx1 = np.where(batch_codes == b1)[0]
            idx2 = np.where(batch_codes == b2)[0]
            if len(idx1) < 2 or len(idx2) < 2:
                continue
            n1 = min(len(idx1), 1000)
            n2 = min(len(idx2), 1000)
            sample1 = np.random.choice(idx1, n1, replace=False)
            sample2 = np.random.choice(idx2, n2, replace=False)
            X1 = X[sample1]
            X2 = X[sample2]
            knn_12 = NearestNeighbors(n_neighbors=min(k, n2)).fit(X2)
            dist12, ind12 = knn_12.kneighbors(X1)
            knn_21 = NearestNeighbors(n_neighbors=min(k, n1)).fit(X1)
            dist21, ind21 = knn_21.kneighbors(X2)
            for local_i, global_i in enumerate(sample1):
                for j_pos in range(ind12.shape[1]):
                    local_j = ind12[local_i, j_pos]
                    global_j = sample2[local_j]
                    neighbors_back_local = ind21[local_j]
                    neighbors_back_global = sample1[neighbors_back_local]
                    if global_i in neighbors_back_global:
                        pairs.append((global_i, global_j))
                        if len(pairs) >= max_pairs:
                            break
                if len(pairs) >= max_pairs:
                    break
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break
    if verbose:
        print(f'MNN pairs found: {len(pairs)}')
    if len(pairs) == 0:
        return (np.array([], dtype=int), np.array([], dtype=int))
    anchor_idx = np.array([p[0] for p in pairs], dtype=int)
    pos_idx = np.array([p[1] for p in pairs], dtype=int)
    return (anchor_idx, pos_idx)

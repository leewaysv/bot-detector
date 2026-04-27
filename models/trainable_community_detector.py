"""
Trainable community detector for CACL-E-Full stage3.

This module is a practical bridge between the static Louvain stage2 and the
original CACL-style trainable community module:

1. encode user features
2. reconstruct user-user adjacency
3. optimize a modularity-inspired loss
4. derive communities from learned user embeddings
5. export enhanced user-user edges for downstream subgraph training
"""

import math

import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from models.hetero_encoder import UserFeatureEncoder

try:
    import community as community_louvain
except ImportError:
    community_louvain = None


def _extract_user_edges(graph):
    edge_list = []
    for edge_type in graph.edge_types:
        if edge_type[0] == "user" and edge_type[2] == "user":
            edge_index = graph[edge_type].edge_index
            if edge_index.numel() > 0:
                edge_list.append(edge_index)
    if not edge_list:
        return torch.empty((2, 0), dtype=torch.long, device=graph["user"].x.device)
    return torch.cat(edge_list, dim=1)


def _build_normalized_user_adj(graph):
    num_users = int(graph["user"].num_nodes)
    device = graph["user"].x.device
    edge_index = _extract_user_edges(graph)
    if edge_index.numel() == 0:
        identity = torch.arange(num_users, device=device, dtype=torch.long).unsqueeze(0).repeat(2, 1)
        values = torch.ones(num_users, device=device)
        adj = torch.sparse_coo_tensor(identity, values, (num_users, num_users)).coalesce()
        dense_adj = torch.eye(num_users, device=device)
        return adj, dense_adj, edge_index

    reverse_edge_index = edge_index[[1, 0]]
    self_loops = torch.arange(num_users, device=device, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    merged = torch.cat([edge_index, reverse_edge_index, self_loops], dim=1)
    merged = torch.unique(merged.t(), dim=0).t().contiguous()

    values = torch.ones(merged.size(1), device=device)
    adj = torch.sparse_coo_tensor(merged, values, (num_users, num_users)).coalesce()
    dense_adj = adj.to_dense()
    degree = dense_adj.sum(dim=1)
    degree_inv_sqrt = torch.pow(degree.clamp(min=1.0), -0.5)
    norm_values = degree_inv_sqrt[adj.indices()[0]] * adj.values() * degree_inv_sqrt[adj.indices()[1]]
    norm_adj = torch.sparse_coo_tensor(adj.indices(), norm_values, adj.size()).coalesce()
    return norm_adj, dense_adj, edge_index


def _estimate_num_communities(edge_index, num_users, max_communities=16):
    if num_users <= 1:
        return 1
    if community_louvain is not None and edge_index.numel() > 0:
        graph_nx = nx.Graph()
        graph_nx.add_nodes_from(range(num_users))
        graph_nx.add_edges_from(edge_index.t().cpu().tolist())
        if graph_nx.number_of_edges() > 0:
            partition = community_louvain.best_partition(graph_nx)
            return max(2, min(max_communities, len(set(partition.values()))))
    estimated = int(math.sqrt(max(num_users, 4)))
    return max(2, min(max_communities, estimated))


def _cluster_embeddings(embeddings, edge_index, max_communities=16):
    num_users = embeddings.size(0)
    if num_users <= 1:
        return {0: 0}

    num_communities = _estimate_num_communities(edge_index, num_users, max_communities=max_communities)
    if num_communities <= 1:
        return {idx: 0 for idx in range(num_users)}

    cluster_labels = KMeans(
        n_clusters=num_communities,
        n_init=20,
        max_iter=300,
        random_state=0,
    ).fit(embeddings.detach().cpu().numpy()).labels_
    return {idx: int(label) for idx, label in enumerate(cluster_labels)}


def _select_enhanced_edges(reconstruct_logits, base_dense_adj, max_new_edges):
    num_users = reconstruct_logits.size(0)
    if num_users <= 1 or max_new_edges <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=reconstruct_logits.device)

    probs = torch.sigmoid(reconstruct_logits).clone()
    probs = torch.triu(probs, diagonal=1)
    mask_existing = torch.triu(base_dense_adj, diagonal=1) > 0
    probs[mask_existing] = 0.0

    flat_scores = probs.flatten()
    nonzero = torch.where(flat_scores > 0)[0]
    if nonzero.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=reconstruct_logits.device)

    topk = min(max_new_edges, nonzero.numel())
    top_vals, top_pos = torch.topk(flat_scores[nonzero], k=topk)
    selected = nonzero[top_pos]
    rows = torch.div(selected, num_users, rounding_mode="floor")
    cols = selected % num_users
    edge_index = torch.stack([rows, cols], dim=0)
    reverse_edge_index = edge_index[[1, 0]]
    return torch.cat([edge_index, reverse_edge_index], dim=1)


class TrainableCommunityDetector(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = config.get("community_hidden_dim", config["hidden_dim"])
        out_dim = config.get("community_out_dim", config["out_dim"])
        self.max_communities = config.get("max_communities", 16)
        self.gamma = config.get("community_gamma", 1.0)
        self.beta = config.get("community_beta", 0.05)
        self.new_edge_ratio = config.get("new_edge_ratio", 0.1)

        self.feature_encoder = UserFeatureEncoder(
            num_prop_dim=config["num_prop_dim"],
            cat_prop_dim=config["cat_prop_dim"],
            des_dim=config["des_dim"],
            tweet_dim=config["tweet_dim"],
            hidden_dim=hidden_dim,
            dropout=config.get("feature_dropout", 0.3),
        )
        self.lin1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(config.get("community_dropout", 0.2))
        self.activation = nn.LeakyReLU(0.1)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_users(self, graph):
        base_feature = self.feature_encoder(
            graph["user"].num_prop,
            graph["user"].cat_prop,
            graph["user"].des_emb,
            graph["user"].tweet_emb,
        )
        adj_norm, dense_adj, user_edge_index = _build_normalized_user_adj(graph)
        hidden = torch.sparse.mm(adj_norm, self.lin1(base_feature))
        hidden = self.dropout(self.activation(hidden))
        embedding = torch.sparse.mm(adj_norm, self.lin2(hidden))
        embedding = self.activation(embedding)
        return embedding, dense_adj, user_edge_index

    def compute_loss(self, reconstruct_logits, dense_adj, embeddings):
        node_num = max(int(dense_adj.size(0)), 1)
        positive_edges = dense_adj.sum().item()
        pos_weight = float(node_num * node_num - positive_edges) / max(positive_edges, 1.0)
        pos_weight = reconstruct_logits.new_tensor(pos_weight)
        reconstruct_loss = F.binary_cross_entropy_with_logits(
            reconstruct_logits.flatten(),
            dense_adj.flatten(),
            pos_weight=pos_weight,
        )

        degree = dense_adj.sum(dim=1, keepdim=True)
        degree_outer = torch.matmul(degree, degree.t()) / max(float(dense_adj.sum().item()), 1.0)
        x2 = torch.sum(embeddings * embeddings, dim=1, keepdim=True)
        pairwise = torch.exp(-self.gamma * (x2 - 2 * torch.matmul(embeddings, embeddings.t()) + x2.t() + 1e-6))
        modularity_loss = ((dense_adj - degree_outer) * pairwise).sum() / max(node_num, 1.0)
        return reconstruct_loss - self.beta * modularity_loss

    def forward(self, graph):
        embeddings, dense_adj, user_edge_index = self.encode_users(graph)
        reconstruct_logits = torch.matmul(embeddings, embeddings.t())
        partition = _cluster_embeddings(embeddings, user_edge_index, max_communities=self.max_communities)
        max_new_edges = min(max(int(user_edge_index.size(1) * self.new_edge_ratio), 1), max(graph["user"].num_nodes, 1))
        enhanced_edge_index = _select_enhanced_edges(reconstruct_logits, dense_adj, max_new_edges=max_new_edges)
        loss = self.compute_loss(reconstruct_logits, dense_adj, embeddings)
        return {
            "embeddings": embeddings,
            "reconstruct_logits": reconstruct_logits,
            "partition": partition,
            "enhanced_edge_index": enhanced_edge_index,
            "loss": loss,
        }

    def match_community_pair(self, partition, embeddings):
        comm_ids = sorted(set(partition.values()))
        if len(comm_ids) <= 1:
            return {}

        comm_repr = {}
        for comm_id in comm_ids:
            node_indices = [idx for idx, label in partition.items() if label == comm_id]
            comm_repr[comm_id] = F.normalize(embeddings[node_indices].mean(dim=0, keepdim=True), dim=1)[0]

        matched = {}
        used = set()
        for comm_id in comm_ids:
            if comm_id in used:
                continue
            best_target = None
            best_score = None
            for other_id in comm_ids:
                if other_id == comm_id or other_id in used:
                    continue
                score = torch.dot(comm_repr[comm_id], comm_repr[other_id]).item()
                if best_score is None or score > best_score:
                    best_score = score
                    best_target = other_id
            if best_target is not None:
                matched[comm_id] = best_target
                used.add(comm_id)
                used.add(best_target)
        return matched


def create_trainable_community_detector(config):
    return TrainableCommunityDetector(config)

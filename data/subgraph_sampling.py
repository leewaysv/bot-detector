"""
Subgraph sampling utilities for CACL-E-Full stage2.

This module restores a lighter but practical version of the original CACL
subgraph training protocol:

1. sample user-centered heterogeneous neighborhoods with NeighborLoader
2. detect communities inside each sampled user-user graph
3. split sampled graphs into community-focused subgraphs
4. optionally produce matched community pairs for cross-view training
"""

import copy
from collections import defaultdict

import networkx as nx
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

try:
    import community as community_louvain
except ImportError:
    community_louvain = None


LOUVAIN_AVAILABLE = community_louvain is not None


def _is_loader_supported_attr(value):
    if isinstance(value, (torch.Tensor, int, float, bool)):
        return True
    return False


def sanitize_graph_for_loader(graph):
    for store in graph.node_stores:
        remove_keys = []
        for key in list(store.keys()):
            value = store[key]
            if not _is_loader_supported_attr(value):
                remove_keys.append(key)
        for key in remove_keys:
            del store[key]

    for store in graph.edge_stores:
        remove_keys = []
        for key in list(store.keys()):
            value = store[key]
            if not _is_loader_supported_attr(value):
                remove_keys.append(key)
        for key in remove_keys:
            del store[key]

    return graph


def parse_num_neighbors(spec, metadata, default_depth=2, default_value=25, tweet_value=None):
    if isinstance(spec, dict):
        return spec

    depth = default_depth
    value = default_value
    if spec:
        parts = str(spec).split("x")
        if len(parts) == 2:
            value = int(parts[0])
            depth = int(parts[1])
        else:
            value = int(parts[0])

    num_neighbors = {}
    for edge_type in metadata[1]:
        edge_value = value
        if tweet_value is not None and (edge_type[0] == "tweet" or edge_type[2] == "tweet"):
            edge_value = tweet_value
        num_neighbors[edge_type] = [edge_value] * depth
    return num_neighbors


def create_neighbor_loaders(
    graph,
    train_batch_size=512,
    eval_batch_size=1024,
    train_num_neighbors=None,
    eval_num_neighbors=None,
    num_workers=0,
    persistent_workers=False,
):
    graph = sanitize_graph_for_loader(graph)
    metadata = graph.metadata()
    train_neighbors = parse_num_neighbors(train_num_neighbors, metadata, default_depth=2, default_value=50, tweet_value=20)
    eval_neighbors = parse_num_neighbors(eval_num_neighbors, metadata, default_depth=2, default_value=25, tweet_value=20)

    common_kwargs = {
        "num_workers": num_workers,
        "persistent_workers": bool(persistent_workers) if num_workers > 0 else False,
    }

    train_loader = NeighborLoader(
        graph,
        num_neighbors=train_neighbors,
        input_nodes=("user", graph["user"].train_mask),
        batch_size=train_batch_size,
        shuffle=True,
        **common_kwargs
    )
    val_loader = NeighborLoader(
        graph,
        num_neighbors=eval_neighbors,
        input_nodes=("user", graph["user"].val_mask),
        batch_size=eval_batch_size,
        shuffle=False,
        **common_kwargs
    )
    test_loader = NeighborLoader(
        graph,
        num_neighbors=eval_neighbors,
        input_nodes=("user", graph["user"].test_mask),
        batch_size=eval_batch_size,
        shuffle=False,
        **common_kwargs
    )
    return train_loader, val_loader, test_loader


def mark_batch_users(sampled_graph):
    user_batch_size = int(getattr(sampled_graph["user"], "batch_size", 0))
    batch_mask = torch.zeros(sampled_graph["user"].num_nodes, dtype=torch.bool)
    if user_batch_size > 0:
        batch_mask[:user_batch_size] = True
    else:
        batch_mask[:] = True
    sampled_graph["user"].batch_mask = batch_mask
    return sampled_graph


def _extract_user_user_edge_index(sampled_graph):
    user_edges = []
    for edge_type in sampled_graph.edge_types:
        if edge_type[0] == "user" and edge_type[2] == "user":
            edge_index = sampled_graph[edge_type].edge_index
            if edge_index.numel() > 0:
                user_edges.append(edge_index)
    if not user_edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.cat(user_edges, dim=1)


def extract_user_user_edge_index(sampled_graph):
    return _extract_user_user_edge_index(sampled_graph)


def detect_louvain_partition(sampled_graph):
    num_users = int(sampled_graph["user"].num_nodes)
    user_edge_index = _extract_user_user_edge_index(sampled_graph)
    if num_users == 0:
        return {}, 0
    if community_louvain is None or user_edge_index.numel() == 0:
        return {idx: 0 for idx in range(num_users)}, 1

    graph_nx = nx.Graph()
    graph_nx.add_nodes_from(range(num_users))
    graph_nx.add_edges_from(user_edge_index.t().cpu().tolist())

    if graph_nx.number_of_edges() == 0:
        return {idx: 0 for idx in range(num_users)}, 1

    partition = community_louvain.best_partition(graph_nx)
    num_communities = len(set(partition.values()))
    return partition, num_communities


def _node_mask_to_indices(mask):
    return torch.where(mask)[0].tolist()


def generate_community_subgraph(sampled_graph, community_id, partition):
    node_types = list(sampled_graph.node_types)
    edge_types = list(sampled_graph.edge_types)

    node_maps = {}
    selected_nodes = {}
    for node_type in node_types:
        if node_type == "user":
            original_indices = [idx for idx in range(sampled_graph["user"].num_nodes) if partition.get(idx) == community_id]
            if not original_indices:
                batch_indices = _node_mask_to_indices(sampled_graph["user"].batch_mask)
                original_indices = batch_indices[:1]
        else:
            original_indices = []
        selected_nodes[node_type] = set(original_indices)

    for edge_type in edge_types:
        edge_index = sampled_graph[edge_type].edge_index
        if edge_index.numel() == 0:
            continue
        src_type, _, dst_type = edge_type
        for src, dst in edge_index.t().tolist():
            include = False
            if src_type == "user" and partition.get(src) == community_id:
                include = True
            if dst_type == "user" and partition.get(dst) == community_id:
                include = True
            if include:
                selected_nodes[src_type].add(src)
                selected_nodes[dst_type].add(dst)

    node_maps = {}
    for node_type in node_types:
        ordered_indices = sorted(selected_nodes[node_type])
        node_maps[node_type] = {old_idx: new_idx for new_idx, old_idx in enumerate(ordered_indices)}
        selected_nodes[node_type] = ordered_indices

    subgraph = HeteroData()
    for node_type in node_types:
        ordered_indices = selected_nodes[node_type]
        if node_type == "user":
            subgraph[node_type].num_prop = sampled_graph[node_type].num_prop[ordered_indices]
            subgraph[node_type].cat_prop = sampled_graph[node_type].cat_prop[ordered_indices]
            subgraph[node_type].des_emb = sampled_graph[node_type].des_emb[ordered_indices]
            subgraph[node_type].tweet_emb = sampled_graph[node_type].tweet_emb[ordered_indices]
            subgraph[node_type].x = sampled_graph[node_type].x[ordered_indices]
            subgraph[node_type].node_label = sampled_graph[node_type].node_label[ordered_indices]
            subgraph[node_type].node_split = sampled_graph[node_type].node_split[ordered_indices]
            subgraph[node_type].batch_mask = sampled_graph[node_type].batch_mask[ordered_indices]
            subgraph[node_type].community_id = torch.tensor(
                [partition.get(idx, community_id) for idx in ordered_indices],
                dtype=torch.long,
            )
            if hasattr(sampled_graph[node_type], "raw_id"):
                subgraph[node_type].raw_id = [sampled_graph[node_type].raw_id[idx] for idx in ordered_indices]
        elif node_type == "tweet":
            subgraph[node_type].x = sampled_graph[node_type].x[ordered_indices]
            if hasattr(sampled_graph[node_type], "tweet_mask"):
                subgraph[node_type].tweet_mask = sampled_graph[node_type].tweet_mask[ordered_indices]
            if hasattr(sampled_graph[node_type], "raw_id"):
                subgraph[node_type].raw_id = [sampled_graph[node_type].raw_id[idx] for idx in ordered_indices]
        subgraph[node_type].num_nodes = len(ordered_indices)

    for edge_type in edge_types:
        src_type, _, dst_type = edge_type
        edge_index = sampled_graph[edge_type].edge_index
        new_edges = [[], []]
        if edge_index.numel() > 0:
            for src, dst in edge_index.t().tolist():
                if src in node_maps[src_type] and dst in node_maps[dst_type]:
                    new_edges[0].append(node_maps[src_type][src])
                    new_edges[1].append(node_maps[dst_type][dst])
        if new_edges[0]:
            subgraph[edge_type].edge_index = torch.tensor(new_edges, dtype=torch.long)
        else:
            subgraph[edge_type].edge_index = torch.empty((2, 0), dtype=torch.long)

    return subgraph


def inject_enhanced_user_edges(sampled_graph, enhanced_user_edge_index):
    if enhanced_user_edge_index is None or enhanced_user_edge_index.numel() == 0:
        return sampled_graph

    graph_aug = copy.deepcopy(sampled_graph)
    target_edge_type = None
    for edge_type in graph_aug.edge_types:
        if edge_type[0] == "user" and edge_type[2] == "user":
            target_edge_type = edge_type
            break
    if target_edge_type is None:
        return graph_aug

    base_edge_index = graph_aug[target_edge_type].edge_index
    merged = torch.cat([base_edge_index, enhanced_user_edge_index.to(base_edge_index.device)], dim=1)
    merged = torch.unique(merged.t(), dim=0).t().contiguous()
    graph_aug[target_edge_type].edge_index = merged
    return graph_aug


def build_partition_subgraphs(sampled_graph, partition, enhanced_user_edge_index=None):
    graph_used = inject_enhanced_user_edges(sampled_graph, enhanced_user_edge_index)
    community_ids = sorted(set(partition.values()))
    subgraphs = []
    for community_id in community_ids:
        subgraph = generate_community_subgraph(graph_used, community_id, partition)
        if subgraph["user"].num_nodes > 0 and bool(subgraph["user"].batch_mask.any()):
            subgraphs.append(subgraph)
    return subgraphs


def match_communities(sampled_graph, partition, embeddings=None):
    comm_to_nodes = defaultdict(list)
    for node_idx, comm_id in partition.items():
        comm_to_nodes[comm_id].append(node_idx)

    community_ids = sorted(comm_to_nodes.keys())
    if len(community_ids) <= 1:
        return {}

    if embeddings is None:
        embeddings = sampled_graph["user"].x

    comm_repr = {}
    for comm_id, node_indices in comm_to_nodes.items():
        node_tensor = embeddings[node_indices]
        comm_repr[comm_id] = torch.nn.functional.normalize(node_tensor.mean(dim=0, keepdim=True), dim=1)[0]

    matched = {}
    used = set()
    for comm_id in community_ids:
        if comm_id in used:
            continue
        best_target = None
        best_score = None
        for other_id in community_ids:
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


class CommunitySubgraphDataset(object):
    def __init__(self, loader, use_community_split=True):
        self.loader = loader
        self.graph = loader.data
        self.use_community_split = use_community_split

    def __len__(self):
        return len(self.loader)

    def iter_subgraphs(self):
        for sampled_graph in self.loader:
            sampled_graph = mark_batch_users(sampled_graph)
            if not self.use_community_split:
                yield sampled_graph
                continue

            partition, _ = detect_louvain_partition(sampled_graph)
            community_ids = sorted(set(partition.values()))
            if not community_ids:
                yield sampled_graph
                continue

            for community_id in community_ids:
                subgraph = generate_community_subgraph(sampled_graph, community_id, partition)
                if subgraph["user"].num_nodes > 0 and bool(subgraph["user"].batch_mask.any()):
                    yield subgraph

    def iter_matched_pairs(self, embeddings_fn=None):
        for sampled_graph in self.loader:
            sampled_graph = mark_batch_users(sampled_graph)
            partition, _ = detect_louvain_partition(sampled_graph)
            if not partition:
                continue

            embeddings = None
            if embeddings_fn is not None:
                embeddings = embeddings_fn(sampled_graph)
            matched_pairs = match_communities(sampled_graph, partition, embeddings=embeddings)
            for comm_a, comm_b in matched_pairs.items():
                subgraph_a = generate_community_subgraph(sampled_graph, comm_a, partition)
                subgraph_b = generate_community_subgraph(sampled_graph, comm_b, partition)
                if bool(subgraph_a["user"].batch_mask.any()) and bool(subgraph_b["user"].batch_mask.any()):
                    yield subgraph_a, subgraph_b


def random_feature_mask(x, drop_rate):
    if drop_rate <= 0:
        return x
    keep_prob = 1.0 - drop_rate
    mask = torch.bernoulli(torch.full((x.size(1),), keep_prob, device=x.device)).bool()
    out = x.clone()
    out[:, ~mask] = 0.0
    return out


def random_edge_drop(edge_index, drop_rate):
    if edge_index.numel() == 0 or drop_rate <= 0:
        return edge_index
    keep_mask = torch.rand(edge_index.size(1), device=edge_index.device) > drop_rate
    if bool(keep_mask.any()):
        return edge_index[:, keep_mask]
    return edge_index[:, :1]


def _expand_node_hardness(node_hardness, num_nodes, device):
    if node_hardness is None:
        return None
    if isinstance(node_hardness, (int, float)):
        return torch.full((num_nodes,), float(node_hardness), device=device)
    hardness = node_hardness.to(device).view(-1)
    if hardness.numel() != num_nodes:
        raise ValueError("node_hardness size {} does not match num_nodes {}".format(hardness.numel(), num_nodes))
    return hardness.clamp(0.0, 1.0)


def _compute_effective_drop_rate(base_drop_rate, hardness, hard_preserve_rate=0.7, easy_augment_scale=0.5):
    if hardness is None:
        return None
    preserve_factor = 1.0 - hard_preserve_rate * hardness
    easy_factor = 1.0 + easy_augment_scale * (1.0 - hardness)
    return (base_drop_rate * preserve_factor * easy_factor).clamp(0.0, 0.95)


def hard_aware_feature_mask(x, base_drop_rate, node_hardness=None, hard_preserve_rate=0.7, easy_augment_scale=0.5):
    if base_drop_rate <= 0 or x.numel() == 0:
        return x
    hardness = _expand_node_hardness(node_hardness, x.size(0), x.device)
    if hardness is None:
        return random_feature_mask(x, base_drop_rate)

    effective_drop = _compute_effective_drop_rate(
        base_drop_rate,
        hardness,
        hard_preserve_rate=hard_preserve_rate,
        easy_augment_scale=easy_augment_scale,
    )
    random_tensor = torch.rand_like(x)
    keep_mask = random_tensor > effective_drop.view(-1, 1)
    return x * keep_mask.float()


def _build_tweet_hardness(sampled_graph, user_hardness):
    if user_hardness is None or sampled_graph["tweet"].num_nodes <= 0:
        return None

    tweet_hardness = torch.zeros(sampled_graph["tweet"].num_nodes, device=user_hardness.device)
    tweet_degree = torch.zeros(sampled_graph["tweet"].num_nodes, device=user_hardness.device)

    for edge_type in sampled_graph.edge_types:
        src_type, _, dst_type = edge_type
        if "tweet" not in edge_type or "user" not in edge_type:
            continue
        edge_index = sampled_graph[edge_type].edge_index.to(user_hardness.device)
        if edge_index.numel() == 0:
            continue

        if src_type == "user" and dst_type == "tweet":
            user_idx, tweet_idx = edge_index[0], edge_index[1]
        elif src_type == "tweet" and dst_type == "user":
            tweet_idx, user_idx = edge_index[0], edge_index[1]
        else:
            continue

        tweet_hardness.index_add_(0, tweet_idx, user_hardness[user_idx])
        tweet_degree.index_add_(0, tweet_idx, torch.ones_like(tweet_idx, dtype=torch.float, device=user_hardness.device))

    has_neighbor = tweet_degree > 0
    if bool(has_neighbor.any()):
        tweet_hardness[has_neighbor] = tweet_hardness[has_neighbor] / tweet_degree[has_neighbor]
    return tweet_hardness.clamp(0.0, 1.0)


def hard_aware_edge_drop(
    edge_index,
    edge_type,
    sampled_graph,
    user_hardness=None,
    tweet_hardness=None,
    base_drop_rate=0.15,
    hard_preserve_rate=0.7,
    easy_augment_scale=0.5,
    same_community_bonus=0.25,
    cross_community_penalty=0.15,
):
    if edge_index.numel() == 0 or base_drop_rate <= 0:
        return edge_index

    src_type, _, dst_type = edge_type
    src_idx = edge_index[0]
    dst_idx = edge_index[1]

    edge_hardness = None
    if src_type == "user" and user_hardness is not None:
        edge_hardness = user_hardness[src_idx]
    elif src_type == "tweet" and tweet_hardness is not None:
        edge_hardness = tweet_hardness[src_idx]

    if dst_type == "user" and user_hardness is not None:
        dst_hardness = user_hardness[dst_idx]
        edge_hardness = dst_hardness if edge_hardness is None else torch.maximum(edge_hardness, dst_hardness)
    elif dst_type == "tweet" and tweet_hardness is not None:
        dst_hardness = tweet_hardness[dst_idx]
        edge_hardness = dst_hardness if edge_hardness is None else torch.maximum(edge_hardness, dst_hardness)

    if edge_hardness is None:
        return random_edge_drop(edge_index, base_drop_rate)

    effective_drop = _compute_effective_drop_rate(
        base_drop_rate,
        edge_hardness,
        hard_preserve_rate=hard_preserve_rate,
        easy_augment_scale=easy_augment_scale,
    )

    if src_type == "user" and dst_type == "user" and hasattr(sampled_graph["user"], "community_id"):
        community_ids = sampled_graph["user"].community_id.to(edge_index.device)
        same_community = community_ids[src_idx] == community_ids[dst_idx]
        effective_drop = effective_drop * (
            1.0
            - same_community_bonus * edge_hardness * same_community.float()
            + cross_community_penalty * edge_hardness * (~same_community).float()
        )
        effective_drop = effective_drop.clamp(0.0, 0.98)

    keep_mask = torch.rand(edge_index.size(1), device=edge_index.device) > effective_drop
    if bool(keep_mask.any()):
        return edge_index[:, keep_mask]
    return edge_index[:, :1]


def community_aware_edge_drop(
    edge_index,
    community_ids,
    view_mode,
    intra_drop_rate=0.1,
    inter_drop_rate=0.4,
    edge_hardness=None,
    hard_same_bonus=0.2,
    hard_cross_penalty=0.15,
):
    if edge_index.numel() == 0 or view_mode is None:
        return edge_index

    src = edge_index[0]
    dst = edge_index[1]
    same_community = community_ids[src] == community_ids[dst]

    if view_mode == "view1":
        keep_prob = torch.where(
            same_community,
            torch.full_like(src, 1.0 - intra_drop_rate, dtype=torch.float),
            torch.full_like(src, inter_drop_rate, dtype=torch.float),
        )
    elif view_mode == "view2":
        keep_prob = torch.where(
            same_community,
            torch.full_like(src, inter_drop_rate, dtype=torch.float),
            torch.full_like(src, 1.0 - intra_drop_rate, dtype=torch.float),
        )
    else:
        return edge_index

    if edge_hardness is not None:
        edge_hardness = edge_hardness.to(edge_index.device).clamp(0.0, 1.0)
        if view_mode == "view1":
            keep_prob = keep_prob + hard_same_bonus * edge_hardness * same_community.float()
            keep_prob = keep_prob - hard_cross_penalty * edge_hardness * (~same_community).float()
        else:
            keep_prob = keep_prob + 0.5 * hard_same_bonus * edge_hardness * same_community.float()
            keep_prob = keep_prob - 0.5 * hard_cross_penalty * edge_hardness * (~same_community).float()
        keep_prob = keep_prob.clamp(0.02, 0.98)

    keep_mask = torch.rand(edge_index.size(1), device=edge_index.device) < keep_prob
    if bool(keep_mask.any()):
        return edge_index[:, keep_mask]
    return edge_index[:, :1]


def augment_subgraph(
    sampled_graph,
    user_drop_rate=0.2,
    tweet_drop_rate=0.1,
    edge_drop_rate=0.15,
    user_hardness=None,
    hard_aware=False,
    hard_preserve_rate=0.7,
    easy_augment_scale=0.5,
    same_community_bonus=0.25,
    cross_community_penalty=0.15,
    community_view=None,
    intra_view_drop_rate=0.1,
    inter_view_drop_rate=0.4,
):
    graph_aug = copy.deepcopy(sampled_graph)
    if hard_aware and user_hardness is not None:
        user_hardness = _expand_node_hardness(user_hardness, graph_aug["user"].num_nodes, graph_aug["user"].x.device)
        tweet_hardness = _build_tweet_hardness(graph_aug, user_hardness)
        graph_aug["user"].num_prop = hard_aware_feature_mask(
            graph_aug["user"].num_prop,
            user_drop_rate,
            node_hardness=user_hardness,
            hard_preserve_rate=hard_preserve_rate,
            easy_augment_scale=easy_augment_scale,
        )
        graph_aug["user"].cat_prop = hard_aware_feature_mask(
            graph_aug["user"].cat_prop,
            user_drop_rate,
            node_hardness=user_hardness,
            hard_preserve_rate=hard_preserve_rate,
            easy_augment_scale=easy_augment_scale,
        )
        graph_aug["user"].des_emb = hard_aware_feature_mask(
            graph_aug["user"].des_emb,
            user_drop_rate,
            node_hardness=user_hardness,
            hard_preserve_rate=hard_preserve_rate,
            easy_augment_scale=easy_augment_scale,
        )
        graph_aug["user"].tweet_emb = hard_aware_feature_mask(
            graph_aug["user"].tweet_emb,
            user_drop_rate,
            node_hardness=user_hardness,
            hard_preserve_rate=hard_preserve_rate,
            easy_augment_scale=easy_augment_scale,
        )
    else:
        tweet_hardness = None
        graph_aug["user"].num_prop = random_feature_mask(graph_aug["user"].num_prop, user_drop_rate)
        graph_aug["user"].cat_prop = random_feature_mask(graph_aug["user"].cat_prop, user_drop_rate)
        graph_aug["user"].des_emb = random_feature_mask(graph_aug["user"].des_emb, user_drop_rate)
        graph_aug["user"].tweet_emb = random_feature_mask(graph_aug["user"].tweet_emb, user_drop_rate)
    graph_aug["user"].x = torch.cat(
        [
            graph_aug["user"].num_prop,
            graph_aug["user"].cat_prop,
            graph_aug["user"].des_emb,
            graph_aug["user"].tweet_emb,
        ],
        dim=1,
    )
    if graph_aug["tweet"].num_nodes > 0:
        if hard_aware and tweet_hardness is not None:
            graph_aug["tweet"].x = hard_aware_feature_mask(
                graph_aug["tweet"].x,
                tweet_drop_rate,
                node_hardness=tweet_hardness,
                hard_preserve_rate=hard_preserve_rate,
                easy_augment_scale=easy_augment_scale,
            )
        else:
            graph_aug["tweet"].x = random_feature_mask(graph_aug["tweet"].x, tweet_drop_rate)

    for edge_type in graph_aug.edge_types:
        edge_index = graph_aug[edge_type].edge_index
        if (
            community_view is not None
            and edge_type[0] == "user"
            and edge_type[2] == "user"
            and hasattr(graph_aug["user"], "community_id")
        ):
            edge_hardness = None
            if user_hardness is not None:
                src_idx = edge_index[0]
                dst_idx = edge_index[1]
                edge_hardness = torch.maximum(user_hardness[src_idx], user_hardness[dst_idx])

            edge_index = community_aware_edge_drop(
                edge_index,
                graph_aug["user"].community_id.to(edge_index.device),
                view_mode=community_view,
                intra_drop_rate=intra_view_drop_rate,
                inter_drop_rate=inter_view_drop_rate,
                edge_hardness=edge_hardness if hard_aware else None,
                hard_same_bonus=same_community_bonus,
                hard_cross_penalty=cross_community_penalty,
            )
            if edge_drop_rate > 0:
                edge_index = random_edge_drop(edge_index, edge_drop_rate * 0.5)
        elif hard_aware and user_hardness is not None:
            edge_index = hard_aware_edge_drop(
                edge_index,
                edge_type,
                graph_aug,
                user_hardness=user_hardness,
                tweet_hardness=tweet_hardness,
                base_drop_rate=edge_drop_rate,
                hard_preserve_rate=hard_preserve_rate,
                easy_augment_scale=easy_augment_scale,
                same_community_bonus=same_community_bonus,
                cross_community_penalty=cross_community_penalty,
            )
        else:
            edge_index = random_edge_drop(edge_index, edge_drop_rate)
        graph_aug[edge_type].edge_index = edge_index
    return graph_aug

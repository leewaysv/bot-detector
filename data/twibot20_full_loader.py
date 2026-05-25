"""
TwiBot-20 full-version graph builder.

This module is the starting point for restoring the original CACL data protocol:

1. use official labels and splits instead of random masks
2. preserve heterogeneous node/edge types
3. save explicit raw-id to index mappings for later feature alignment

The builder intentionally focuses on graph protocol recovery first. Feature
encoding can be attached in later stages once the official user/tweet alignment
is fully verified.
"""

import json
import os
import pickle
from datetime import datetime
from glob import glob

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import HeteroData


SPLIT_MAP = {
    "train": 0,
    "dev": 1,
    "val": 1,
    "valid": 1,
    "test": 2,
    "support": 3,
}

LABEL_MAP = {
    "human": 0,
    "bot": 1,
}


class TwiBot20FullPaths(object):
    def __init__(self, raw_data_dir, save_graph_path=None, save_summary_path=None):
        self.raw_data_dir = raw_data_dir
        self.save_graph_path = save_graph_path
        self.save_summary_path = save_summary_path


def _require_file(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    return path


def _search_file_recursively(base_dir, target_name):
    pattern = os.path.join(base_dir, "**", target_name)
    candidates = sorted(glob(pattern, recursive=True))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def _resolve_named_file(base_dir, target_name):
    direct_path = os.path.join(base_dir, target_name)
    if os.path.isfile(direct_path):
        return direct_path
    return _search_file_recursively(base_dir, target_name)


def _require_named_file(base_dir, target_name):
    path = _resolve_named_file(base_dir, target_name)
    if path is None:
        raise FileNotFoundError(
            "Required file not found under {}: {}".format(base_dir, target_name)
        )
    return path


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def _find_first_existing(base_dir, candidates):
    for name in candidates:
        path = _resolve_named_file(base_dir, name)
        if path is not None:
            return path
    return None


def _normalize_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return f"u{raw}"


def _normalize_tweet_id(raw_id):
    return str(raw_id).strip()


def _normalize_generic_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _normalize_split(raw_split):
    key = str(raw_split).strip().lower()
    if key not in SPLIT_MAP:
        raise ValueError(f"Unsupported split name: {raw_split}")
    return SPLIT_MAP[key]


def _normalize_label(raw_label):
    key = str(raw_label).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError(f"Unsupported label name: {raw_label}")
    return LABEL_MAP[key]


def load_label_table(raw_data_dir):
    label_path = _require_named_file(raw_data_dir, "label.csv")
    table = pd.read_csv(label_path)
    labels = {}
    for _, row in table.iterrows():
        labels[_normalize_user_id(row["id"])] = _normalize_label(row["label"])
    return labels


def load_split_table(raw_data_dir):
    split_path = _require_named_file(raw_data_dir, "split.csv")
    table = pd.read_csv(split_path)
    splits = {}
    for _, row in table.iterrows():
        splits[_normalize_user_id(row["id"])] = _normalize_split(row["split"])
    return splits


def load_user_metadata(raw_data_dir):
    combined = _find_first_existing(raw_data_dir, ["node_info.json"])
    if combined is not None:
        items = _load_json(combined)
    else:
        items = []
        for name in ["train.json", "dev.json", "support.json", "test.json"]:
            path = _resolve_named_file(raw_data_dir, name)
            if path is not None:
                items.extend(_load_json(path))

    users = {}
    for item in items:
        profile = item.get("profile")
        if not profile or profile.get("id") is None:
            continue
        user_id = _normalize_user_id(profile["id"])
        users[user_id] = item
    return users


def load_tweet_metadata(raw_data_dir):
    node_path = _find_first_existing(raw_data_dir, ["node.json"])
    if node_path is None:
        return {}

    items = _load_json(node_path)
    tweets = {}
    for item in items:
        if item.get("id") is None:
            continue
        tweet_id = _normalize_tweet_id(item["id"])
        tweets[tweet_id] = item
    return tweets


def _calc_activate_days(created_at):
    if created_at is None:
        return 0.0
    created_at = str(created_at).strip()
    if not created_at:
        return 0.0
    try:
        create_date = datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
        crawl_date = datetime.strptime("2020 09 28 +0000", "%Y %m %d %z")
        return float((crawl_date - create_date).days)
    except Exception:
        return 0.0


def _build_user_raw_features(user_ids, user_metadata):
    num_fields = [
        "followers_count",
        "friends_count",
        "listed_count",
        "created_at",
        "favourites_count",
        "statuses_count",
    ]
    bool_fields = [
        "protected",
        "geo_enabled",
        "verified",
        "contributors_enabled",
        "is_translator",
        "is_translation_enabled",
        "profile_background_tile",
        "profile_use_background_image",
        "has_extended_profile",
        "default_profile",
        "default_profile_image",
    ]

    num_rows = []
    cat_rows = []
    for user_id in user_ids:
        item = user_metadata.get(user_id, {})
        profile = item.get("profile", {})
        num_row = []
        for field in num_fields:
            value = profile.get(field)
            if field == "created_at":
                num_row.append(_calc_activate_days(value))
            else:
                try:
                    num_row.append(float(value) if value is not None else 0.0)
                except Exception:
                    num_row.append(0.0)
        cat_row = []
        for field in bool_fields:
            value = str(profile.get(field, "")).strip().lower()
            cat_row.append(1.0 if value in {"true", "1"} else 0.0)
        num_rows.append(num_row)
        cat_rows.append(cat_row)

    num_prop = torch.tensor(num_rows, dtype=torch.float)
    if num_prop.numel() > 0:
        scaler = StandardScaler()
        num_prop = torch.from_numpy(scaler.fit_transform(num_prop.numpy())).float()
        num_prop = torch.nan_to_num(num_prop, nan=0.0, posinf=0.0, neginf=0.0)
    cat_prop = torch.tensor(cat_rows, dtype=torch.float)
    return num_prop, cat_prop


def _load_optional_tensor(path, expected_rows=None):
    if path is None or not os.path.exists(path):
        return None
    tensor = torch.load(path)
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.tensor(tensor)
    tensor = tensor.float()
    if expected_rows is not None and tensor.size(0) != expected_rows:
        return None
    return tensor


def load_user_id_index_map(path):
    if path is None or not os.path.exists(path):
        return None

    suffix = os.path.splitext(path)[1].lower()
    if suffix in {".pkl", ".pickle"}:
        with open(path, "rb") as fp:
            mapping = pickle.load(fp)
    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as fp:
            mapping = json.load(fp)
    elif suffix == ".pt":
        mapping = torch.load(path)
    else:
        raise ValueError("Unsupported map file type: {}".format(path))

    normalized = {}
    for raw_user_id, index in mapping.items():
        normalized[_normalize_generic_user_id(raw_user_id)] = int(index)
    return normalized


def infer_default_user_id_map_path(processed_user_dir):
    if processed_user_dir is None:
        return None
    for name in ["user_id_map.pkl", "user_id_map.json", "user_id_map.pt"]:
        candidate = os.path.join(processed_user_dir, name)
        if os.path.exists(candidate):
            return candidate
    return None


def infer_user_id_map_from_feature_paths(*feature_paths):
    checked_dirs = []
    for path in feature_paths:
        if path is None:
            continue
        parent_dir = os.path.dirname(path)
        if not parent_dir or parent_dir in checked_dirs:
            continue
        checked_dirs.append(parent_dir)
        inferred = infer_default_user_id_map_path(parent_dir)
        if inferred is not None:
            return inferred
    return None


def align_tensor_by_user_ids(graph_user_ids, tensor, processed_user_id_to_idx):
    if tensor is None or processed_user_id_to_idx is None:
        return tensor, {
            "aligned": False,
            "matched_users": 0,
            "missing_users": len(graph_user_ids),
            "coverage": 0.0,
        }

    aligned = torch.zeros((len(graph_user_ids), tensor.size(1)), dtype=tensor.dtype)
    matched_users = 0
    missing_users = []
    for new_idx, user_id in enumerate(graph_user_ids):
        old_idx = processed_user_id_to_idx.get(_normalize_generic_user_id(user_id))
        if old_idx is None or old_idx >= tensor.size(0):
            missing_users.append(user_id)
            continue
        aligned[new_idx] = tensor[old_idx]
        matched_users += 1

    return aligned, {
        "aligned": True,
        "matched_users": matched_users,
        "missing_users": len(missing_users),
        "coverage": float(matched_users) / max(len(graph_user_ids), 1),
        "missing_user_examples": missing_users[:20],
    }


def attach_stage1_features(
    graph,
    user_metadata,
    processed_user_dir=None,
    processed_des_path=None,
    processed_tweet_path=None,
    processed_user_id_map_path=None,
    processed_des_user_id_map_path=None,
    processed_tweet_user_id_map_path=None,
    tweet_node_dim=32,
):
    user_ids = list(graph["user"].raw_id)
    num_prop, cat_prop = _build_user_raw_features(user_ids, user_metadata)
    num_users = len(user_ids)

    if processed_user_dir is not None:
        if processed_des_path is None:
            processed_des_path = os.path.join(processed_user_dir, "des_tensor.pt")
        if processed_tweet_path is None:
            processed_tweet_path = os.path.join(processed_user_dir, "tweets_tensor.pt")
        if processed_user_id_map_path is None:
            processed_user_id_map_path = infer_default_user_id_map_path(processed_user_dir)
    if processed_des_user_id_map_path is None:
        processed_des_user_id_map_path = processed_user_id_map_path
    if processed_tweet_user_id_map_path is None:
        processed_tweet_user_id_map_path = processed_user_id_map_path

    if processed_des_user_id_map_path is None:
        processed_des_user_id_map_path = infer_user_id_map_from_feature_paths(processed_des_path)
    if processed_tweet_user_id_map_path is None:
        processed_tweet_user_id_map_path = infer_user_id_map_from_feature_paths(processed_tweet_path)

    processed_des_user_id_to_idx = load_user_id_index_map(processed_des_user_id_map_path)
    processed_tweet_user_id_to_idx = load_user_id_index_map(processed_tweet_user_id_map_path)

    des_alignment = None
    tweet_alignment = None
    des_emb = None
    tweet_emb = None

    if processed_des_path is not None and os.path.exists(processed_des_path):
        if processed_des_user_id_to_idx is not None:
            des_emb_raw = _load_optional_tensor(processed_des_path, expected_rows=None)
            des_emb, des_alignment = align_tensor_by_user_ids(user_ids, des_emb_raw, processed_des_user_id_to_idx)
        else:
            des_emb = _load_optional_tensor(processed_des_path, expected_rows=num_users)
    if des_emb is None and processed_des_path is not None and os.path.exists(processed_des_path):
        des_emb_raw = _load_optional_tensor(processed_des_path, expected_rows=None)
        des_emb = des_emb_raw if des_emb_raw is not None and des_emb_raw.size(0) == num_users else None

    if processed_tweet_path is not None and os.path.exists(processed_tweet_path):
        if processed_tweet_user_id_to_idx is not None:
            tweet_emb_raw = _load_optional_tensor(processed_tweet_path, expected_rows=None)
            tweet_emb, tweet_alignment = align_tensor_by_user_ids(user_ids, tweet_emb_raw, processed_tweet_user_id_to_idx)
        else:
            tweet_emb = _load_optional_tensor(processed_tweet_path, expected_rows=num_users)
    if tweet_emb is None and processed_tweet_path is not None and os.path.exists(processed_tweet_path):
        tweet_emb_raw = _load_optional_tensor(processed_tweet_path, expected_rows=None)
        tweet_emb = tweet_emb_raw if tweet_emb_raw is not None and tweet_emb_raw.size(0) == num_users else None

    if des_emb is None:
        des_emb = torch.zeros((num_users, 1), dtype=torch.float)
    else:
        des_emb = F.normalize(des_emb, p=2, dim=1)

    if tweet_emb is None:
        tweet_emb = torch.zeros((num_users, 1), dtype=torch.float)
    else:
        tweet_emb = F.normalize(tweet_emb, p=2, dim=1)

    graph["user"].num_prop = num_prop
    graph["user"].cat_prop = cat_prop
    graph["user"].des_emb = des_emb
    graph["user"].tweet_emb = tweet_emb
    graph["user"].x = torch.cat([num_prop, cat_prop, des_emb, tweet_emb], dim=1)

    num_tweets = graph["tweet"].num_nodes
    graph["tweet"].x = torch.zeros((num_tweets, tweet_node_dim), dtype=torch.float)
    graph["tweet"].tweet_mask = torch.ones(num_tweets, dtype=torch.bool)

    feature_summary = {
        "num_prop_dim": int(num_prop.size(1)),
        "cat_prop_dim": int(cat_prop.size(1)),
        "des_dim": int(des_emb.size(1)),
        "tweet_dim": int(tweet_emb.size(1)),
        "tweet_node_dim": int(graph["tweet"].x.size(1)),
        "des_source": processed_des_path if processed_des_path and os.path.exists(processed_des_path) else None,
        "tweet_source": processed_tweet_path if processed_tweet_path and os.path.exists(processed_tweet_path) else None,
        "processed_user_id_map_path": processed_user_id_map_path if processed_user_id_map_path and os.path.exists(processed_user_id_map_path) else None,
        "processed_des_user_id_map_path": processed_des_user_id_map_path if processed_des_user_id_map_path and os.path.exists(processed_des_user_id_map_path) else None,
        "processed_tweet_user_id_map_path": processed_tweet_user_id_map_path if processed_tweet_user_id_map_path and os.path.exists(processed_tweet_user_id_map_path) else None,
        "des_alignment": des_alignment if des_alignment is not None else (
            "row-count direct load" if processed_des_path and os.path.exists(processed_des_path) else "not used"
        ),
        "tweet_alignment": tweet_alignment if tweet_alignment is not None else (
            "row-count direct load" if processed_tweet_path and os.path.exists(processed_tweet_path) else "not used"
        ),
    }
    return graph, feature_summary


def load_full_graph_with_features(
    graph_path,
    raw_data_dir,
    processed_user_dir=None,
    processed_des_path=None,
    processed_tweet_path=None,
    processed_user_id_map_path=None,
    processed_des_user_id_map_path=None,
    processed_tweet_user_id_map_path=None,
    tweet_node_dim=32,
):
    graph = torch.load(graph_path)
    user_metadata = load_user_metadata(raw_data_dir)
    graph, feature_summary = attach_stage1_features(
        graph,
        user_metadata=user_metadata,
        processed_user_dir=processed_user_dir,
        processed_des_path=processed_des_path,
        processed_tweet_path=processed_tweet_path,
        processed_user_id_map_path=processed_user_id_map_path,
        processed_des_user_id_map_path=processed_des_user_id_map_path,
        processed_tweet_user_id_map_path=processed_tweet_user_id_map_path,
        tweet_node_dim=tweet_node_dim,
    )
    return graph, feature_summary


class TwiBot20FullGraphBuilder:
    def __init__(self, raw_data_dir):
        self.raw_data_dir = raw_data_dir
        self.labels = load_label_table(raw_data_dir)
        self.splits = load_split_table(raw_data_dir)
        self.user_metadata = load_user_metadata(raw_data_dir)
        self.tweet_metadata = load_tweet_metadata(raw_data_dir)

    def _register_user(
        self,
        user_id,
        user_id_to_idx,
        user_ids,
    ):
        if user_id not in user_id_to_idx:
            user_id_to_idx[user_id] = len(user_ids)
            user_ids.append(user_id)
        return user_id_to_idx[user_id]

    def _register_tweet(
        self,
        tweet_id,
        tweet_id_to_idx,
        tweet_ids,
    ):
        if tweet_id not in tweet_id_to_idx:
            tweet_id_to_idx[tweet_id] = len(tweet_ids)
            tweet_ids.append(tweet_id)
        return tweet_id_to_idx[tweet_id]

    def build(self):
        edge_path = _require_named_file(self.raw_data_dir, "edge.csv")
        edges = pd.read_csv(edge_path)

        user_id_to_idx = {}
        tweet_id_to_idx = {}
        user_ids = []
        tweet_ids = []

        relation_edges = {
            ("user", "follow", "user"): [[], []],
            ("user", "friend", "user"): [[], []],
            ("user", "post", "tweet"): [[], []],
        }

        for user_id in sorted(set(self.labels.keys()) | set(self.splits.keys()) | set(self.user_metadata.keys())):
            self._register_user(user_id, user_id_to_idx, user_ids)

        for _, row in edges.iterrows():
            source = _normalize_user_id(row["source_id"])
            relation = str(row["relation"]).strip()
            target = str(row["target_id"]).strip()

            if relation in {"follow", "friend"}:
                source_idx = self._register_user(source, user_id_to_idx, user_ids)
                target_idx = self._register_user(_normalize_user_id(target), user_id_to_idx, user_ids)
                relation_edges[("user", relation, "user")][0].append(source_idx)
                relation_edges[("user", relation, "user")][1].append(target_idx)
            elif relation == "post":
                source_idx = self._register_user(source, user_id_to_idx, user_ids)
                tweet_idx = self._register_tweet(_normalize_tweet_id(target), tweet_id_to_idx, tweet_ids)
                relation_edges[("user", "post", "tweet")][0].append(source_idx)
                relation_edges[("user", "post", "tweet")][1].append(tweet_idx)

        for tweet_id in self.tweet_metadata.keys():
            self._register_tweet(tweet_id, tweet_id_to_idx, tweet_ids)

        graph = HeteroData()
        graph["user"].num_nodes = len(user_ids)
        graph["tweet"].num_nodes = len(tweet_ids)

        user_label = torch.full((len(user_ids),), -1, dtype=torch.long)
        user_split = torch.full((len(user_ids),), -1, dtype=torch.long)
        for user_id, idx in user_id_to_idx.items():
            if user_id in self.labels:
                user_label[idx] = self.labels[user_id]
            if user_id in self.splits:
                user_split[idx] = self.splits[user_id]

        graph["user"].node_label = user_label
        graph["user"].node_split = user_split
        graph["user"].train_mask = user_split == 0
        graph["user"].val_mask = user_split == 1
        graph["user"].test_mask = user_split == 2
        graph["user"].support_mask = user_split == 3

        # Placeholder features for graph serialization and loader compatibility.
        graph["user"].x = torch.zeros((len(user_ids), 1), dtype=torch.float)
        graph["tweet"].x = torch.zeros((len(tweet_ids), 1), dtype=torch.float)

        for edge_type, edge_lists in relation_edges.items():
            if edge_lists[0]:
                edge_index = torch.tensor(edge_lists, dtype=torch.long)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            graph[edge_type].edge_index = edge_index

        # Add reverse edges for later hetero message passing convenience.
        if graph["user", "post", "tweet"].edge_index.numel() > 0:
            post_edge_index = graph["user", "post", "tweet"].edge_index
            graph["tweet", "rev_post", "user"].edge_index = post_edge_index[[1, 0]]
        else:
            graph["tweet", "rev_post", "user"].edge_index = torch.empty((2, 0), dtype=torch.long)

        graph["user"].raw_id = user_ids
        graph["tweet"].raw_id = tweet_ids
        summary = {
            "num_users": len(user_ids),
            "num_tweets": len(tweet_ids),
            "num_labeled_users": int((user_label != -1).sum().item()),
            "split_counts": {
                "train": int((user_split == 0).sum().item()),
                "val": int((user_split == 1).sum().item()),
                "test": int((user_split == 2).sum().item()),
                "support": int((user_split == 3).sum().item()),
                "unknown": int((user_split == -1).sum().item()),
            },
            "label_counts": {
                "human": int((user_label == 0).sum().item()),
                "bot": int((user_label == 1).sum().item()),
                "unknown": int((user_label == -1).sum().item()),
            },
            "edge_counts": {
                "follow": int(graph["user", "follow", "user"].edge_index.size(1)),
                "friend": int(graph["user", "friend", "user"].edge_index.size(1)),
                "post": int(graph["user", "post", "tweet"].edge_index.size(1)),
            },
        }
        return graph, summary


def build_and_save_twibot20_full_graph(paths):
    builder = TwiBot20FullGraphBuilder(paths.raw_data_dir)
    graph, summary = builder.build()

    if paths.save_graph_path:
        os.makedirs(os.path.dirname(paths.save_graph_path), exist_ok=True)
        torch.save(graph, paths.save_graph_path)

    if paths.save_summary_path:
        os.makedirs(os.path.dirname(paths.save_summary_path), exist_ok=True)
        with open(paths.save_summary_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)

    return graph, summary

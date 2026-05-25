"""
TwiBot-22 first-phase full graph builder and feature loader.

This module focuses on the realistic first deployment stage for TwiBot-22:

1. use official label.csv / split.csv / edge.csv / user.json
2. preserve all labeled users and user-user graph structure
3. defer raw tweet-text reconstruction to an optional later stage
4. keep the same CACL-E-Full graph/feature interface as other datasets
"""

import csv
import json
import os
import pickle
from datetime import datetime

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

USER_USER_RELATIONS = {
    "following",
    "followers",
    "followed",
    "mentioned",
    "replied",
}

def _parse_datetime(value):
    text = str(value or "").strip()
    if not text:
        raise ValueError("Empty datetime string")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if len(text) >= 6 and (text[-6] in {"+", "-"}) and text[-3] == ":":
        text = text[:-3] + text[-2:]
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S%z")


CRAWL_DATE = _parse_datetime("2022-05-01 00:00:00+00:00")


class TwiBot22FullPaths(object):
    def __init__(self, raw_data_dir, save_graph_path=None, save_summary_path=None):
        self.raw_data_dir = raw_data_dir
        self.save_graph_path = save_graph_path
        self.save_summary_path = save_summary_path


def _require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError("Required file not found: {}".format(path))
    return path


def _load_json_stream(path):
    try:
        import ijson

        with open(path, "r", encoding="utf-8") as fp:
            for item in ijson.items(fp, "item"):
                yield item
        return
    except ImportError:
        pass

    with open(path, "r", encoding="utf-8") as fp:
        items = json.load(fp)
    for item in items:
        yield item


def _normalize_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _normalize_generic_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _normalize_split(raw_split):
    key = str(raw_split).strip().lower()
    if key not in SPLIT_MAP:
        raise ValueError("Unsupported split name: {}".format(raw_split))
    return SPLIT_MAP[key]


def _normalize_label(raw_label):
    key = str(raw_label).strip().lower()
    if key not in LABEL_MAP:
        raise ValueError("Unsupported label name: {}".format(raw_label))
    return LABEL_MAP[key]


def load_label_table(raw_data_dir):
    label_path = _require_file(os.path.join(raw_data_dir, "label.csv"))
    labels = {}
    with open(label_path, "r", encoding="utf-8", errors="ignore") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            labels[_normalize_user_id(row["id"])] = _normalize_label(row["label"])
    return labels


def load_split_table(raw_data_dir):
    split_path = _require_file(os.path.join(raw_data_dir, "split.csv"))
    splits = {}
    with open(split_path, "r", encoding="utf-8", errors="ignore") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            splits[_normalize_user_id(row["id"])] = _normalize_split(row["split"])
    return splits


def load_user_metadata(raw_data_dir):
    user_path = _require_file(os.path.join(raw_data_dir, "user.json"))
    users = {}
    for item in _load_json_stream(user_path):
        if item.get("id") is None:
            continue
        user_id = _normalize_user_id(item["id"])
        users[user_id] = {"profile": item}
    return users


def _safe_float(value):
    try:
        if value is None or value == "":
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def _calc_activate_days(created_at):
    created_at = str(created_at or "").strip()
    if not created_at:
        return 0.0
    try:
        create_date = _parse_datetime(created_at)
        return float((CRAWL_DATE - create_date).days)
    except Exception:
        return 0.0


def _build_user_raw_features(user_ids, user_metadata):
    num_rows = []
    cat_rows = []
    for user_id in user_ids:
        item = user_metadata.get(user_id, {})
        profile = item.get("profile", {})
        metrics = profile.get("public_metrics", {}) or {}

        followers = _safe_float(metrics.get("followers_count"))
        following = _safe_float(metrics.get("following_count"))
        tweets = _safe_float(metrics.get("tweet_count"))
        listed = _safe_float(metrics.get("listed_count"))
        ratio = following / max(followers + 1.0, 1.0)
        activate_days = _calc_activate_days(profile.get("created_at"))

        num_rows.append([followers, following, listed, activate_days, tweets, ratio])
        cat_rows.append(
            [
                1.0 if bool(profile.get("verified", False)) else 0.0,
                1.0 if bool(profile.get("protected", False)) else 0.0,
                1.0 if str(profile.get("description") or "").strip() else 0.0,
                1.0 if str(profile.get("url") or "").strip() else 0.0,
            ]
        )

    num_prop = torch.tensor(num_rows, dtype=torch.float)
    if num_prop.numel() > 0:
        scaler = StandardScaler()
        num_prop = torch.from_numpy(scaler.fit_transform(num_prop.numpy())).float()
        num_prop = torch.nan_to_num(num_prop, nan=0.0, posinf=0.0, neginf=0.0)
    cat_prop = torch.tensor(cat_rows, dtype=torch.float)
    return num_prop, cat_prop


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


class TwiBot22FullGraphBuilder(object):
    def __init__(self, raw_data_dir):
        self.raw_data_dir = raw_data_dir
        self.labels = load_label_table(raw_data_dir)
        self.splits = load_split_table(raw_data_dir)
        self.user_metadata = load_user_metadata(raw_data_dir)

    def _register_user(self, user_id, user_id_to_idx, user_ids):
        if user_id not in user_id_to_idx:
            user_id_to_idx[user_id] = len(user_ids)
            user_ids.append(user_id)
        return user_id_to_idx[user_id]

    def build(self):
        edge_path = _require_file(os.path.join(self.raw_data_dir, "edge.csv"))

        user_id_to_idx = {}
        user_ids = []
        relation_edges = {}

        for user_id in sorted(set(self.labels.keys()) | set(self.splits.keys()) | set(self.user_metadata.keys())):
            self._register_user(user_id, user_id_to_idx, user_ids)

        user_set = set(user_ids)
        skipped_non_user = 0
        skipped_non_selected_relation = 0
        total_edges_seen = 0

        with open(edge_path, "r", encoding="utf-8", errors="ignore") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                total_edges_seen += 1
                source = _normalize_user_id(row["source_id"])
                target_raw = str(row["target_id"]).strip()
                relation = str(row["relation"]).strip()

                if relation not in USER_USER_RELATIONS:
                    skipped_non_selected_relation += 1
                    continue
                if not target_raw.startswith("u"):
                    skipped_non_user += 1
                    continue

                target = _normalize_user_id(target_raw)
                if source not in user_set or target not in user_set:
                    continue

                edge_type = ("user", relation, "user")
                if edge_type not in relation_edges:
                    relation_edges[edge_type] = [[], []]

                source_idx = user_id_to_idx[source]
                target_idx = user_id_to_idx[target]
                relation_edges[edge_type][0].append(source_idx)
                relation_edges[edge_type][1].append(target_idx)

        graph = HeteroData()
        graph["user"].num_nodes = len(user_ids)
        graph["tweet"].num_nodes = 0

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

        graph["user"].x = torch.zeros((len(user_ids), 1), dtype=torch.float)
        graph["tweet"].x = torch.zeros((0, 1), dtype=torch.float)

        for edge_type, edge_lists in relation_edges.items():
            if edge_lists[0]:
                edge_index = torch.tensor(edge_lists, dtype=torch.long)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            graph[edge_type].edge_index = edge_index

        graph["user", "post", "tweet"].edge_index = torch.empty((2, 0), dtype=torch.long)
        graph["tweet", "rev_post", "user"].edge_index = torch.empty((2, 0), dtype=torch.long)

        graph["user"].raw_id = user_ids
        graph["tweet"].raw_id = []

        summary = {
            "num_users": len(user_ids),
            "num_tweets": 0,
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
                relation: int(graph["user", relation, "user"].edge_index.size(1))
                for _, relation, _ in relation_edges.keys()
            },
            "total_edges_seen": total_edges_seen,
            "skipped_non_selected_relation": skipped_non_selected_relation,
            "skipped_non_user_target": skipped_non_user,
            "selected_user_user_relations": sorted(USER_USER_RELATIONS),
        }
        return graph, summary


def build_and_save_twibot22_full_graph(paths):
    builder = TwiBot22FullGraphBuilder(paths.raw_data_dir)
    graph, summary = builder.build()

    if paths.save_graph_path:
        os.makedirs(os.path.dirname(paths.save_graph_path), exist_ok=True)
        torch.save(graph, paths.save_graph_path)

    if paths.save_summary_path:
        os.makedirs(os.path.dirname(paths.save_summary_path), exist_ok=True)
        with open(paths.save_summary_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)

    return graph, summary

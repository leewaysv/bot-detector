"""
Cresci-15 full-version graph builder and feature loader.

This module adapts the CACL-E-Full pipeline to Cresci-15 by:

1. merging the five public Cresci-15 subsets into one binary dataset
2. generating a reproducible stratified train/val/test split
3. preserving heterogeneous user/tweet nodes and user-user relations
4. exposing the same graph + feature attachment interface used by stage1/2/3
"""

import csv
import json
import os
import pickle
from datetime import datetime

import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import HeteroData


SPLIT_MAP = {
    "train": 0,
    "val": 1,
    "test": 2,
    "support": 3,
}

SUBSET_LABEL_MAP = {
    "E13.csv": 0,
    "TFP.csv": 0,
    "FSF.csv": 1,
    "INT.csv": 1,
    "TWT.csv": 1,
}

CRAWL_DATE = datetime.strptime("2015-02-15 00:00:00 +0000", "%Y-%m-%d %H:%M:%S %z")


class Cresci15FullPaths(object):
    def __init__(
        self,
        raw_data_dir,
        save_graph_path=None,
        save_summary_path=None,
        split_seed=42,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
    ):
        self.raw_data_dir = raw_data_dir
        self.save_graph_path = save_graph_path
        self.save_summary_path = save_summary_path
        self.split_seed = split_seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio


def _require_dir(path):
    if not os.path.isdir(path):
        raise FileNotFoundError("Required directory not found: {}".format(path))
    return path


def _require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError("Required file not found: {}".format(path))
    return path


def _iter_clean_csv_rows(path):
    with open(path, "rb") as fp:
        cleaned_lines = (line.replace(b"\x00", b"") for line in fp)
        decoded_lines = (line.decode("utf-8", errors="ignore") for line in cleaned_lines)
        reader = csv.DictReader(decoded_lines)
        for row in reader:
            yield {key: value for key, value in row.items()}


def _normalize_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _normalize_tweet_id(raw_id):
    return str(raw_id).strip()


def _normalize_generic_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _safe_float(value):
    try:
        if value is None or value == "":
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def _safe_bool(value):
    return 1.0 if str(value or "").strip().lower() in {"true", "1"} else 0.0


def _calc_activate_days(created_at):
    created_at = str(created_at or "").strip()
    if not created_at:
        return 0.0
    try:
        create_date = datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y")
        return float((CRAWL_DATE - create_date).days)
    except Exception:
        return 0.0


def _validate_split_ratios(train_ratio, val_ratio, test_ratio):
    ratio_sum = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            "Split ratios must sum to 1.0, got train/val/test = {:.4f}/{:.4f}/{:.4f}".format(
                train_ratio,
                val_ratio,
                test_ratio,
            )
        )


def _get_subset_dirs(raw_data_dir):
    subset_dirs = []
    for subset_name in ["E13.csv", "FSF.csv", "INT.csv", "TFP.csv", "TWT.csv"]:
        subset_dir = os.path.join(raw_data_dir, subset_name)
        _require_dir(subset_dir)
        subset_dirs.append((subset_name, subset_dir))
    return subset_dirs


def load_user_metadata(raw_data_dir):
    users = {}
    for subset_name, subset_dir in _get_subset_dirs(raw_data_dir):
        users_path = _require_file(os.path.join(subset_dir, "users.csv"))
        for row in _iter_clean_csv_rows(users_path):
            user_id = _normalize_user_id(row.get("id"))
            row["dataset"] = subset_name
            users[user_id] = {"profile": row, "subset": subset_name}
    return users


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
        "default_profile",
        "default_profile_image",
        "profile_background_tile",
        "profile_use_background_image",
    ]

    num_rows = []
    cat_rows = []
    for user_id in user_ids:
        item = user_metadata.get(user_id, {})
        profile = item.get("profile", {})
        num_row = []
        for field in num_fields:
            if field == "created_at":
                num_row.append(_calc_activate_days(profile.get(field)))
            else:
                num_row.append(_safe_float(profile.get(field)))
        cat_row = [_safe_bool(profile.get(field)) for field in bool_fields]
        num_rows.append(num_row)
        cat_rows.append(cat_row)

    num_prop = torch.tensor(num_rows, dtype=torch.float)
    if num_prop.numel() > 0:
        scaler = StandardScaler()
        num_prop = torch.from_numpy(scaler.fit_transform(num_prop.numpy())).float()
        num_prop = torch.nan_to_num(num_prop, nan=0.0, posinf=0.0, neginf=0.0)
    cat_prop = torch.tensor(cat_rows, dtype=torch.float)
    return num_prop, cat_prop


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


def _assign_stratified_splits(user_ids, labels, seed, train_ratio, val_ratio, test_ratio):
    _validate_split_ratios(train_ratio, val_ratio, test_ratio)

    labeled_indices = [idx for idx, label in enumerate(labels) if label in {0, 1}]
    labeled_labels = [labels[idx] for idx in labeled_indices]
    if not labeled_indices:
        return torch.full((len(user_ids),), -1, dtype=torch.long)

    train_idx, temp_idx = train_test_split(
        labeled_indices,
        test_size=(1.0 - train_ratio),
        random_state=seed,
        stratify=labeled_labels,
    )

    temp_labels = [labels[idx] for idx in temp_idx]
    if val_ratio <= 0:
        val_idx = []
        test_idx = temp_idx
    elif test_ratio <= 0:
        val_idx = temp_idx
        test_idx = []
    else:
        val_share = val_ratio / max(val_ratio + test_ratio, 1e-8)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=(1.0 - val_share),
            random_state=seed,
            stratify=temp_labels,
        )

    user_split = torch.full((len(user_ids),), -1, dtype=torch.long)
    user_split[torch.tensor(train_idx, dtype=torch.long)] = SPLIT_MAP["train"]
    if val_idx:
        user_split[torch.tensor(val_idx, dtype=torch.long)] = SPLIT_MAP["val"]
    if test_idx:
        user_split[torch.tensor(test_idx, dtype=torch.long)] = SPLIT_MAP["test"]
    return user_split


class Cresci15FullGraphBuilder(object):
    def __init__(self, raw_data_dir, split_seed=42, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2):
        self.raw_data_dir = raw_data_dir
        self.user_metadata = load_user_metadata(raw_data_dir)
        self.split_seed = split_seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    def _register_user(self, user_id, user_id_to_idx, user_ids):
        if user_id not in user_id_to_idx:
            user_id_to_idx[user_id] = len(user_ids)
            user_ids.append(user_id)
        return user_id_to_idx[user_id]

    def _register_tweet(self, tweet_id, tweet_id_to_idx, tweet_ids):
        if tweet_id not in tweet_id_to_idx:
            tweet_id_to_idx[tweet_id] = len(tweet_ids)
            tweet_ids.append(tweet_id)
        return tweet_id_to_idx[tweet_id]

    def build(self):
        user_id_to_idx = {}
        tweet_id_to_idx = {}
        user_ids = []
        tweet_ids = []

        relation_edges = {
            ("user", "follow", "user"): [[], []],
            ("user", "friend", "user"): [[], []],
            ("user", "post", "tweet"): [[], []],
        }

        labeled_user_ids = []
        labeled_user_labels = []
        internal_user_set = set()

        for subset_name, subset_dir in _get_subset_dirs(self.raw_data_dir):
            label = SUBSET_LABEL_MAP[subset_name]

            users_path = _require_file(os.path.join(subset_dir, "users.csv"))
            for row in _iter_clean_csv_rows(users_path):
                user_id = _normalize_user_id(row.get("id"))
                self._register_user(user_id, user_id_to_idx, user_ids)
                labeled_user_ids.append(user_id)
                labeled_user_labels.append(label)
                internal_user_set.add(user_id)

        for subset_name, subset_dir in _get_subset_dirs(self.raw_data_dir):
            tweets_path = _require_file(os.path.join(subset_dir, "tweets.csv"))
            for row in _iter_clean_csv_rows(tweets_path):
                user_id = _normalize_user_id(row.get("user_id"))
                if user_id not in internal_user_set:
                    continue
                tweet_id = _normalize_tweet_id(row.get("id"))
                source_idx = user_id_to_idx[user_id]
                tweet_idx = self._register_tweet(tweet_id, tweet_id_to_idx, tweet_ids)
                relation_edges[("user", "post", "tweet")][0].append(source_idx)
                relation_edges[("user", "post", "tweet")][1].append(tweet_idx)

            friends_path = _require_file(os.path.join(subset_dir, "friends.csv"))
            for row in _iter_clean_csv_rows(friends_path):
                source = _normalize_user_id(row.get("source_id"))
                target = _normalize_user_id(row.get("target_id"))
                if source not in internal_user_set or target not in internal_user_set:
                    continue
                source_idx = user_id_to_idx[source]
                target_idx = user_id_to_idx[target]
                relation_edges[("user", "friend", "user")][0].append(source_idx)
                relation_edges[("user", "friend", "user")][1].append(target_idx)

            followers_path = _require_file(os.path.join(subset_dir, "followers.csv"))
            for row in _iter_clean_csv_rows(followers_path):
                source = _normalize_user_id(row.get("source_id"))
                target = _normalize_user_id(row.get("target_id"))
                if source not in internal_user_set or target not in internal_user_set:
                    continue
                source_idx = user_id_to_idx[source]
                target_idx = user_id_to_idx[target]
                relation_edges[("user", "follow", "user")][0].append(source_idx)
                relation_edges[("user", "follow", "user")][1].append(target_idx)

        graph = HeteroData()
        graph["user"].num_nodes = len(user_ids)
        graph["tweet"].num_nodes = len(tweet_ids)

        user_label = torch.full((len(user_ids),), -1, dtype=torch.long)
        for user_id, label in zip(labeled_user_ids, labeled_user_labels):
            user_label[user_id_to_idx[user_id]] = int(label)

        user_split = _assign_stratified_splits(
            user_ids=user_ids,
            labels=user_label.tolist(),
            seed=self.split_seed,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
        )

        graph["user"].node_label = user_label
        graph["user"].node_split = user_split
        graph["user"].train_mask = user_split == SPLIT_MAP["train"]
        graph["user"].val_mask = user_split == SPLIT_MAP["val"]
        graph["user"].test_mask = user_split == SPLIT_MAP["test"]
        graph["user"].support_mask = user_split == SPLIT_MAP["support"]

        graph["user"].x = torch.zeros((len(user_ids), 1), dtype=torch.float)
        graph["tweet"].x = torch.zeros((len(tweet_ids), 1), dtype=torch.float)

        for edge_type, edge_lists in relation_edges.items():
            if edge_lists[0]:
                edge_index = torch.tensor(edge_lists, dtype=torch.long)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            graph[edge_type].edge_index = edge_index

        if graph["user", "post", "tweet"].edge_index.numel() > 0:
            post_edge_index = graph["user", "post", "tweet"].edge_index
            graph["tweet", "rev_post", "user"].edge_index = post_edge_index[[1, 0]]
        else:
            graph["tweet", "rev_post", "user"].edge_index = torch.empty((2, 0), dtype=torch.long)

        graph["user"].raw_id = user_ids
        graph["tweet"].raw_id = tweet_ids

        num_labeled_users = int((user_label != -1).sum().item())
        summary = {
            "num_users": len(user_ids),
            "num_labeled_users": num_labeled_users,
            "num_unlabeled_context_users": len(user_ids) - num_labeled_users,
            "num_tweets": len(tweet_ids),
            "split_seed": self.split_seed,
            "split_counts": {
                "train": int((user_split == SPLIT_MAP["train"]).sum().item()),
                "val": int((user_split == SPLIT_MAP["val"]).sum().item()),
                "test": int((user_split == SPLIT_MAP["test"]).sum().item()),
                "support": int((user_split == SPLIT_MAP["support"]).sum().item()),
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
            "subset_label_map": {
                "E13.csv": "human",
                "TFP.csv": "human",
                "FSF.csv": "bot",
                "INT.csv": "bot",
                "TWT.csv": "bot",
            },
        }
        return graph, summary


def build_and_save_cresci15_full_graph(paths):
    builder = Cresci15FullGraphBuilder(
        raw_data_dir=paths.raw_data_dir,
        split_seed=paths.split_seed,
        train_ratio=paths.train_ratio,
        val_ratio=paths.val_ratio,
        test_ratio=paths.test_ratio,
    )
    graph, summary = builder.build()

    if paths.save_graph_path:
        os.makedirs(os.path.dirname(paths.save_graph_path), exist_ok=True)
        torch.save(graph, paths.save_graph_path)

    if paths.save_summary_path:
        os.makedirs(os.path.dirname(paths.save_summary_path), exist_ok=True)
        with open(paths.save_summary_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)

    return graph, summary

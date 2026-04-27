"""
Build formally aligned Cresci-15 text features from raw CSV files.

This script:

1. builds or loads the formal Cresci-15 graph
2. uses graph["user"].raw_id as the authoritative user order
3. extracts profile descriptions from users.csv
4. aggregates tweet text from tweets.csv by user
5. encodes them with BERT
6. saves des_tensor.pt / tweets_tensor.pt / user_id_map.json
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.cresci15_full_loader import (
    Cresci15FullPaths,
    build_and_save_cresci15_full_graph,
    load_full_graph_with_features,
    load_user_metadata,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate formal raw Cresci-15 text features")
    parser.add_argument("--raw-data-dir", type=str, required=True, help="Cresci-15 root directory.")
    parser.add_argument("--graph-path", type=str, default=None, help="Full graph path. Built automatically if missing.")
    parser.add_argument("--build-graph-if-missing", type=int, default=1)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--bert-model-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--description-max-length", type=int, default=128)
    parser.add_argument("--tweet-max-length", type=int, default=256)
    parser.add_argument("--max-tweets-per-user", type=int, default=8)
    parser.add_argument("--max-chars-per-user-tweets", type=int, default=1200)
    parser.add_argument("--description-mode", type=str, default="name_description", choices=["name_description", "description_only"])
    parser.add_argument("--save-user-id-map", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    return parser.parse_args()


def ensure_graph(args):
    graph_path = args.graph_path
    if graph_path is None:
        graph_path = os.path.join(ROOT_DIR, "artifacts", "cresci15_full_graph.pt")

    if os.path.exists(graph_path):
        return graph_path

    if not bool(args.build_graph_if_missing):
        raise FileNotFoundError("Graph file not found and auto-build disabled: {}".format(graph_path))

    summary_path = os.path.splitext(graph_path)[0] + "_summary.json"
    os.makedirs(os.path.dirname(graph_path), exist_ok=True)
    _, summary = build_and_save_cresci15_full_graph(
        Cresci15FullPaths(
            raw_data_dir=args.raw_data_dir,
            save_graph_path=graph_path,
            save_summary_path=summary_path,
            split_seed=args.split_seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return graph_path


def resolve_bert_model_path(explicit_path=None):
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    candidates.extend(
        [
            os.path.join(ROOT_DIR, "models", "bert-base-uncased"),
            os.path.join(os.path.dirname(ROOT_DIR), "CACL-E", "models", "bert-base-uncased"),
            "bert-base-uncased",
        ]
    )
    for candidate in candidates:
        if candidate == "bert-base-uncased":
            return candidate
        if os.path.exists(candidate):
            return candidate
    return "bert-base-uncased"


def resolve_device(device_arg):
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _iter_clean_csv_rows(path):
    with open(path, "rb") as fp:
        cleaned_lines = (line.replace(b"\x00", b"") for line in fp)
        decoded_lines = (line.decode("utf-8", errors="ignore") for line in cleaned_lines)
        reader = csv.DictReader(decoded_lines)
        for row in reader:
            yield row


def _normalize_user_id(raw_id):
    raw = str(raw_id).strip()
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _normalize_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return " ".join(text.strip().split())


def build_description_text(item, mode):
    profile = item.get("profile", {})
    name = str(profile.get("name") or "").strip()
    description = str(profile.get("description") or "").strip()
    if mode == "description_only":
        return description
    if name and description:
        return "{}: {}".format(name, description)
    return name or description


def encode_batch(texts, tokenizer, model, device, max_length):
    with torch.no_grad():
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        outputs = model(**encoded)
        if hasattr(outputs, "last_hidden_state"):
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
        else:
            cls_embeddings = outputs[0][:, 0, :]
        return cls_embeddings.detach().cpu().float()


def encode_text_map(texts_by_user_id, ordered_user_ids, tokenizer, model, device, batch_size, max_length, desc):
    hidden_size = int(model.config.hidden_size)
    features = torch.zeros((len(ordered_user_ids), hidden_size), dtype=torch.float32)

    pending_texts = []
    pending_indices = []
    encoded_count = 0
    empty_count = 0

    for user_index, user_id in enumerate(tqdm(ordered_user_ids, desc=desc)):
        text = _normalize_text(texts_by_user_id.get(user_id, ""))
        if not text:
            empty_count += 1
            continue

        pending_texts.append(text)
        pending_indices.append(user_index)
        if len(pending_texts) >= batch_size:
            batch_embeddings = encode_batch(pending_texts, tokenizer, model, device, max_length)
            features[pending_indices] = batch_embeddings
            encoded_count += len(pending_indices)
            pending_texts = []
            pending_indices = []

    if pending_texts:
        batch_embeddings = encode_batch(pending_texts, tokenizer, model, device, max_length)
        features[pending_indices] = batch_embeddings
        encoded_count += len(pending_indices)

    return features, {
        "encoded_users": encoded_count,
        "empty_users": empty_count,
        "hidden_size": hidden_size,
        "max_length": max_length,
    }


def extract_description_texts(user_metadata, ordered_user_ids, description_mode):
    texts = {}
    for user_id in ordered_user_ids:
        item = user_metadata.get(user_id, {})
        texts[user_id] = build_description_text(item, description_mode)
    return texts


def aggregate_user_tweets(raw_data_dir, ordered_user_ids, max_tweets_per_user, max_chars_per_user_tweets):
    user_texts = defaultdict(list)
    subset_names = ["E13.csv", "FSF.csv", "INT.csv", "TFP.csv", "TWT.csv"]
    for subset_name in subset_names:
        tweets_path = os.path.join(raw_data_dir, subset_name, "tweets.csv")
        for row in _iter_clean_csv_rows(tweets_path):
            user_id = _normalize_user_id(row.get("user_id"))
            if len(user_texts[user_id]) >= max_tweets_per_user:
                continue
            text = _normalize_text(row.get("text"))
            if not text:
                continue
            user_texts[user_id].append(text)

    aggregated = {}
    users_with_tweets = 0
    for user_id in ordered_user_ids:
        texts = user_texts.get(user_id, [])
        if texts:
            users_with_tweets += 1
        combined = " [SEP] ".join(texts)
        if max_chars_per_user_tweets > 0:
            combined = combined[:max_chars_per_user_tweets]
        aggregated[user_id] = combined

    return aggregated, {
        "users_with_tweets": users_with_tweets,
        "users_without_tweets": len(ordered_user_ids) - users_with_tweets,
        "tweet_text_coverage": float(users_with_tweets) / max(len(ordered_user_ids), 1),
        "max_tweets_per_user": max_tweets_per_user,
        "max_chars_per_user_tweets": max_chars_per_user_tweets,
    }


def save_user_id_map(ordered_user_ids, save_path):
    mapping = {user_id: index for index, user_id in enumerate(ordered_user_ids)}
    with open(save_path, "w", encoding="utf-8") as fp:
        json.dump(mapping, fp, ensure_ascii=False, indent=2)
    return mapping


def main():
    args = parse_args()
    graph_path = ensure_graph(args)

    graph, _ = load_full_graph_with_features(
        graph_path=graph_path,
        raw_data_dir=args.raw_data_dir,
        processed_des_path=None,
        processed_tweet_path=None,
        processed_user_dir=None,
        processed_user_id_map_path=None,
        tweet_node_dim=32,
    )
    ordered_user_ids = list(graph["user"].raw_id)
    os.makedirs(args.save_dir, exist_ok=True)

    report = {
        "raw_data_dir": args.raw_data_dir,
        "graph_path": graph_path,
        "save_dir": args.save_dir,
        "num_users": len(ordered_user_ids),
    }

    if bool(args.save_user_id_map):
        user_id_map_path = os.path.join(args.save_dir, "user_id_map.json")
        save_user_id_map(ordered_user_ids, user_id_map_path)
        report["user_id_map_path"] = user_id_map_path

    model_path = resolve_bert_model_path(args.bert_model_path)
    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    model = model.to(device)
    model.eval()

    print("[*] Using BERT model: {}".format(model_path))
    print("[*] Using device: {}".format(device))

    user_metadata = load_user_metadata(args.raw_data_dir)
    description_texts = extract_description_texts(user_metadata, ordered_user_ids, args.description_mode)
    des_tensor, des_stats = encode_text_map(
        description_texts,
        ordered_user_ids,
        tokenizer,
        model,
        device,
        args.batch_size,
        args.description_max_length,
        "Encoding descriptions",
    )
    des_path = os.path.join(args.save_dir, "des_tensor.pt")
    torch.save(des_tensor, des_path)
    report["description"] = {
        "path": des_path,
        "shape": list(des_tensor.shape),
        "mode": args.description_mode,
        "stats": des_stats,
    }

    aggregated_tweet_texts, tweet_agg_stats = aggregate_user_tweets(
        args.raw_data_dir,
        ordered_user_ids,
        max_tweets_per_user=args.max_tweets_per_user,
        max_chars_per_user_tweets=args.max_chars_per_user_tweets,
    )
    tweet_tensor, tweet_encode_stats = encode_text_map(
        aggregated_tweet_texts,
        ordered_user_ids,
        tokenizer,
        model,
        device,
        args.batch_size,
        args.tweet_max_length,
        "Encoding user tweets",
    )
    tweet_path = os.path.join(args.save_dir, "tweets_tensor.pt")
    torch.save(tweet_tensor, tweet_path)
    report["tweet"] = {
        "path": tweet_path,
        "shape": list(tweet_tensor.shape),
        "aggregation": tweet_agg_stats,
        "encoding": tweet_encode_stats,
    }

    report_path = os.path.join(args.save_dir, "preprocess_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

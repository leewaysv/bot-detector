"""
Build first-phase formally aligned TwiBot-22 features from compact raw files.

This script intentionally only depends on:

1. edge.csv
2. user.json
3. label.csv
4. split.csv

At this stage we encode profile descriptions from user.json and generate a
strictly aligned user_id_map.json. Tweet-side features can either:

1. remain zero-filled placeholders, or
2. be encoded from an uploaded per-user aggregated tweet-text file
"""

import argparse
import json
import os
import sys

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.twibot22_full_loader import (
    TwiBot22FullPaths,
    build_and_save_twibot22_full_graph,
    load_full_graph_with_features,
    load_user_metadata,
    _normalize_user_id,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate first-phase TwiBot-22 raw features")
    parser.add_argument("--raw-data-dir", type=str, required=True, help="Directory containing edge.csv/user.json/label.csv/split.csv")
    parser.add_argument("--graph-path", type=str, default=None, help="Full graph path. Built automatically if missing.")
    parser.add_argument("--build-graph-if-missing", type=int, default=1)
    parser.add_argument("--save-dir", type=str, required=True, help="Directory to save des/tweets tensors and user_id_map.")
    parser.add_argument("--bert-model-path", type=str, default=None, help="Local model path or HuggingFace model name.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--description-max-length", type=int, default=128)
    parser.add_argument("--description-mode", type=str, default="name_description", choices=["name_description", "description_only"])
    parser.add_argument("--save-user-id-map", type=int, default=1)
    parser.add_argument("--tweet-text-path", type=str, default=None, help="Optional json/jsonl file containing aggregated user tweet text.")
    parser.add_argument("--tweet-max-length", type=int, default=256)
    parser.add_argument(
        "--tweet-feature-mode",
        type=str,
        default="zeros",
        choices=["zeros", "aggregated_text"],
        help="Choose between zero-filled tweet embeddings and aggregated per-user tweet text encoding.",
    )
    parser.add_argument("--tweet-embedding-dim", type=int, default=768)
    return parser.parse_args()


def ensure_graph(args):
    graph_path = args.graph_path
    if graph_path is None:
        graph_path = os.path.join(ROOT_DIR, "artifacts", "twibot22_full_graph.pt")

    if os.path.exists(graph_path):
        return graph_path

    if not bool(args.build_graph_if_missing):
        raise FileNotFoundError("Graph file not found and auto-build disabled: {}".format(graph_path))

    summary_path = os.path.splitext(graph_path)[0] + "_summary.json"
    os.makedirs(os.path.dirname(graph_path), exist_ok=True)
    _, summary = build_and_save_twibot22_full_graph(
        TwiBot22FullPaths(
            raw_data_dir=args.raw_data_dir,
            save_graph_path=graph_path,
            save_summary_path=summary_path,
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


def build_description_text(item, mode):
    profile = item.get("profile", {})
    name = str(profile.get("name") or "").strip()
    description = str(profile.get("description") or "").strip()
    if mode == "description_only":
        return description
    if name and description:
        return "{}: {}".format(name, description)
    return name or description


def _normalize_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return " ".join(text.strip().split())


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


def load_aggregated_tweet_texts(path):
    if path is None:
        return {}
    if not os.path.exists(path):
        raise FileNotFoundError("Aggregated tweet text file not found: {}".format(path))

    suffix = os.path.splitext(path)[1].lower()
    tweet_texts = {}

    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                user_id = _normalize_user_id(item.get("user_id"))
                if not user_id:
                    continue
                tweet_texts[user_id] = str(item.get("text") or "")
        return tweet_texts

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as fp:
            obj = json.load(fp)
        if isinstance(obj, dict):
            for user_id, text in obj.items():
                key = _normalize_user_id(user_id)
                if key:
                    tweet_texts[key] = str(text or "")
            return tweet_texts
        if isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict):
                    continue
                user_id = _normalize_user_id(item.get("user_id"))
                if not user_id:
                    continue
                tweet_texts[user_id] = str(item.get("text") or "")
            return tweet_texts

    raise ValueError("Unsupported aggregated tweet text file type: {}".format(path))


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
        "tweet_feature_mode": args.tweet_feature_mode,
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

    if args.tweet_feature_mode == "aggregated_text":
        if not args.tweet_text_path:
            raise ValueError("--tweet-text-path is required when --tweet-feature-mode=aggregated_text")
        aggregated_tweet_texts = load_aggregated_tweet_texts(args.tweet_text_path)
        tweet_tensor, tweet_encode_stats = encode_text_map(
            aggregated_tweet_texts,
            ordered_user_ids,
            tokenizer,
            model,
            device,
            args.batch_size,
            args.tweet_max_length,
            "Encoding aggregated user tweets",
        )
        tweet_report = {
            "path": None,
            "shape": list(tweet_tensor.shape),
            "source": args.tweet_text_path,
            "mode": "aggregated_text",
            "stats": tweet_encode_stats,
            "input_rows": len(aggregated_tweet_texts),
        }
    else:
        tweet_tensor = torch.zeros((len(ordered_user_ids), args.tweet_embedding_dim), dtype=torch.float32)
        tweet_report = {
            "path": None,
            "shape": list(tweet_tensor.shape),
            "source": "zero-filled placeholder",
            "mode": "zeros",
            "note": "First-phase TwiBot-22 preprocessing does not require tweet_*.json files.",
        }

    tweet_path = os.path.join(args.save_dir, "tweets_tensor.pt")
    torch.save(tweet_tensor, tweet_path)
    tweet_report["path"] = tweet_path
    report["tweet"] = tweet_report

    report_path = os.path.join(args.save_dir, "preprocess_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

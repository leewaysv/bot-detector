"""
Extract aggregated per-user tweet text from TwiBot-22 raw tweet shards.

This script is designed for the practical "Scheme A" workflow:

1. run locally on the full TwiBot-22 raw dataset
2. stream tweet_*.json files without generating embeddings locally
3. aggregate a small amount of tweet text per user
4. save a lightweight jsonl file for later upload to the server

The server can then encode the aggregated text into `tweets_tensor.pt` without
requiring the original 90G raw tweet shards.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

from tqdm import tqdm


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract aggregated TwiBot-22 user tweet texts")
    parser.add_argument("--raw-data-dir", type=str, required=True, help="Directory containing split.csv/label.csv/tweet_*.json")
    parser.add_argument("--output-path", type=str, required=True, help="Output jsonl path.")
    parser.add_argument("--report-path", type=str, default=None, help="Optional report json path.")
    parser.add_argument("--max-tweets-per-user", type=int, default=5)
    parser.add_argument("--max-chars-per-user", type=int, default=1200)
    parser.add_argument("--max-chars-per-tweet", type=int, default=280)
    parser.add_argument(
        "--target-user-source",
        type=str,
        default="split_or_label",
        choices=["split", "label", "split_or_label"],
        help="Which files to use for selecting target users.",
    )
    parser.add_argument(
        "--tweet-files",
        type=str,
        default="auto",
        help="Comma-separated tweet shard names. Default auto discovers tweet_*.json under raw-data-dir.",
    )
    parser.add_argument("--min-text-length", type=int, default=1)
    return parser.parse_args()


def _normalize_user_id(raw_id):
    raw = str(raw_id or "").strip()
    if not raw:
        return ""
    if raw.startswith("u"):
        return raw
    return "u{}".format(raw)


def _normalize_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return " ".join(text.strip().split())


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


def load_target_users(raw_data_dir, target_user_source):
    target_users = set()

    if target_user_source in {"split", "split_or_label"}:
        split_path = os.path.join(raw_data_dir, "split.csv")
        if os.path.exists(split_path):
            with open(split_path, "r", encoding="utf-8", errors="ignore") as fp:
                reader = csv.DictReader(fp)
                for row in reader:
                    user_id = _normalize_user_id(row.get("id"))
                    if user_id:
                        target_users.add(user_id)

    if target_user_source in {"label", "split_or_label"}:
        label_path = os.path.join(raw_data_dir, "label.csv")
        if os.path.exists(label_path):
            with open(label_path, "r", encoding="utf-8", errors="ignore") as fp:
                reader = csv.DictReader(fp)
                for row in reader:
                    user_id = _normalize_user_id(row.get("id"))
                    if user_id:
                        target_users.add(user_id)

    if not target_users:
        raise FileNotFoundError("No target users were found from split.csv/label.csv under {}".format(raw_data_dir))
    return target_users


def resolve_tweet_files(raw_data_dir, tweet_files_arg):
    if tweet_files_arg and tweet_files_arg != "auto":
        files = []
        for item in tweet_files_arg.split(","):
            name = item.strip()
            if not name:
                continue
            path = os.path.join(raw_data_dir, name)
            if not os.path.exists(path):
                raise FileNotFoundError("Tweet shard not found: {}".format(path))
            files.append(path)
        if not files:
            raise ValueError("No valid tweet shard paths were provided.")
        return files

    discovered = []
    for name in sorted(os.listdir(raw_data_dir)):
        if name.startswith("tweet_") and name.endswith(".json"):
            discovered.append(os.path.join(raw_data_dir, name))
    if not discovered:
        raise FileNotFoundError("No tweet_*.json files were found under {}".format(raw_data_dir))
    return discovered


def extract_author_id(tweet_item):
    for key in ["author_id", "user_id"]:
        value = tweet_item.get(key)
        if value:
            user_id = _normalize_user_id(value)
            if user_id:
                return user_id
    author = tweet_item.get("author")
    if isinstance(author, dict):
        for key in ["id", "author_id", "user_id"]:
            value = author.get(key)
            if value:
                user_id = _normalize_user_id(value)
                if user_id:
                    return user_id
    return ""


def aggregate_user_tweets(args, target_users, tweet_paths):
    user_tweets = defaultdict(list)
    total_tweets_seen = 0
    matched_tweets = 0

    for tweet_path in tweet_paths:
        print("[*] Scanning {}".format(tweet_path))
        for item in tqdm(_load_json_stream(tweet_path), desc=os.path.basename(tweet_path)):
            total_tweets_seen += 1
            user_id = extract_author_id(item)
            if not user_id or user_id not in target_users:
                continue

            if len(user_tweets[user_id]) >= args.max_tweets_per_user:
                continue

            text = _normalize_text(item.get("text"))
            if len(text) < args.min_text_length:
                continue

            if args.max_chars_per_tweet > 0:
                text = text[: args.max_chars_per_tweet]
            if not text:
                continue

            user_tweets[user_id].append(text)
            matched_tweets += 1

    aggregated = {}
    for user_id, texts in user_tweets.items():
        merged = " [SEP] ".join(texts)
        if args.max_chars_per_user > 0:
            merged = merged[: args.max_chars_per_user]
        if merged:
            aggregated[user_id] = merged

    return aggregated, {
        "total_tweets_seen": total_tweets_seen,
        "matched_tweets": matched_tweets,
        "users_with_tweets": len(aggregated),
        "users_without_tweets": max(len(target_users) - len(aggregated), 0),
        "target_users": len(target_users),
        "coverage": float(len(aggregated)) / max(len(target_users), 1),
        "tweet_shards": [os.path.basename(path) for path in tweet_paths],
        "max_tweets_per_user": args.max_tweets_per_user,
        "max_chars_per_user": args.max_chars_per_user,
        "max_chars_per_tweet": args.max_chars_per_tweet,
    }


def save_jsonl(output_path, aggregated_texts):
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fp:
        for user_id in sorted(aggregated_texts.keys()):
            row = {
                "user_id": user_id,
                "text": aggregated_texts[user_id],
            }
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    target_users = load_target_users(args.raw_data_dir, args.target_user_source)
    tweet_paths = resolve_tweet_files(args.raw_data_dir, args.tweet_files)
    aggregated_texts, report = aggregate_user_tweets(args, target_users, tweet_paths)

    save_jsonl(args.output_path, aggregated_texts)
    report["output_path"] = args.output_path
    report["output_rows"] = len(aggregated_texts)

    report_path = args.report_path
    if report_path is None:
        report_path = os.path.splitext(args.output_path)[0] + "_report.json"
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

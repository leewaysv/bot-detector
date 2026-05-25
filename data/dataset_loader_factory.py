"""
Dataset loader registry for CACL-E-Full.

This module provides a thin dispatch layer so stage1/2/3 scripts can switch
between TwiBot-20, TwiBot-22, and Cresci-15 without duplicating the full
training code.
"""

import os

from data.cresci15_full_loader import (
    Cresci15FullPaths,
    build_and_save_cresci15_full_graph,
    load_full_graph_with_features as load_cresci15_full_graph_with_features,
)
from data.twibot20_full_loader import (
    TwiBot20FullPaths,
    build_and_save_twibot20_full_graph,
    load_full_graph_with_features as load_twibot20_full_graph_with_features,
)
from data.twibot22_full_loader import (
    TwiBot22FullPaths,
    build_and_save_twibot22_full_graph,
    load_full_graph_with_features as load_twibot22_full_graph_with_features,
)


SUPPORTED_DATASETS = {"twibot20", "twibot22", "cresci15"}


def add_dataset_cli_args(parser):
    parser.add_argument("--dataset", type=str, default="twibot20", choices=sorted(SUPPORTED_DATASETS))
    parser.add_argument("--split-seed", type=int, default=42, help="Used by datasets that require generated splits, e.g. Cresci-15.")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    return parser


def _normalize_dataset_name(dataset):
    key = str(dataset).strip().lower()
    if key not in SUPPORTED_DATASETS:
        raise ValueError("Unsupported dataset: {}. Choices: {}".format(dataset, sorted(SUPPORTED_DATASETS)))
    return key


def get_default_graph_path(root_dir, dataset):
    dataset = _normalize_dataset_name(dataset)
    if dataset == "twibot20":
        return os.path.join(root_dir, "artifacts", "twibot20_full_graph.pt")
    if dataset == "twibot22":
        return os.path.join(root_dir, "artifacts", "twibot22_full_graph.pt")
    return os.path.join(root_dir, "artifacts", "cresci15_full_graph.pt")


def build_and_save_full_graph_for_dataset(dataset, args, save_graph_path, save_summary_path):
    dataset = _normalize_dataset_name(dataset)
    if dataset == "twibot20":
        return build_and_save_twibot20_full_graph(
            TwiBot20FullPaths(
                raw_data_dir=args.raw_data_dir,
                save_graph_path=save_graph_path,
                save_summary_path=save_summary_path,
            )
        )
    if dataset == "twibot22":
        return build_and_save_twibot22_full_graph(
            TwiBot22FullPaths(
                raw_data_dir=args.raw_data_dir,
                save_graph_path=save_graph_path,
                save_summary_path=save_summary_path,
            )
        )

    return build_and_save_cresci15_full_graph(
        Cresci15FullPaths(
            raw_data_dir=args.raw_data_dir,
            save_graph_path=save_graph_path,
            save_summary_path=save_summary_path,
            split_seed=args.split_seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
    )


def load_full_graph_with_features_for_dataset(dataset, graph_path, args):
    dataset = _normalize_dataset_name(dataset)
    common_kwargs = {
        "graph_path": graph_path,
        "raw_data_dir": args.raw_data_dir,
        "processed_user_dir": getattr(args, "processed_user_dir", None),
        "processed_user_id_map_path": getattr(args, "processed_user_id_map_path", None),
        "processed_des_user_id_map_path": getattr(args, "processed_des_user_id_map_path", None),
        "processed_tweet_user_id_map_path": getattr(args, "processed_tweet_user_id_map_path", None),
        "processed_des_path": getattr(args, "processed_des_path", None),
        "processed_tweet_path": getattr(args, "processed_tweet_path", None),
        "tweet_node_dim": getattr(args, "tweet_node_dim", 32),
    }
    if dataset == "twibot20":
        return load_twibot20_full_graph_with_features(**common_kwargs)
    if dataset == "twibot22":
        return load_twibot22_full_graph_with_features(**common_kwargs)
    return load_cresci15_full_graph_with_features(**common_kwargs)

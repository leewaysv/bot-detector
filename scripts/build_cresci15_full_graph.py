"""
Build a heterogeneous Cresci-15 graph with merged binary labels and generated split.
"""

import argparse
import json
import os
import sys


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.cresci15_full_loader import Cresci15FullPaths, build_and_save_cresci15_full_graph


def parse_args():
    parser = argparse.ArgumentParser(description="Build Cresci-15 full heterogeneous graph")
    parser.add_argument("--raw-data-dir", type=str, required=True, help="Directory containing E13.csv/FSF.csv/INT.csv/TFP.csv/TWT.csv subfolders")
    parser.add_argument("--save-graph-path", type=str, default=None, help="Path to save graph.pt")
    parser.add_argument("--save-summary-path", type=str, default=None, help="Path to save summary.json")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    return parser.parse_args()


def main():
    args = parse_args()
    _, summary = build_and_save_cresci15_full_graph(
        Cresci15FullPaths(
            raw_data_dir=args.raw_data_dir,
            save_graph_path=args.save_graph_path,
            save_summary_path=args.save_summary_path,
            split_seed=args.split_seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

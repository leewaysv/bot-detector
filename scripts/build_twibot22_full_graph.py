"""
Build a first-phase TwiBot-22 full graph from official compact raw files.
"""

import argparse
import json
import os
import sys


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.twibot22_full_loader import TwiBot22FullPaths, build_and_save_twibot22_full_graph


def parse_args():
    parser = argparse.ArgumentParser(description="Build TwiBot-22 full graph")
    parser.add_argument("--raw-data-dir", type=str, required=True, help="Directory containing edge.csv/user.json/label.csv/split.csv")
    parser.add_argument("--save-graph-path", type=str, default=None, help="Path to save graph.pt")
    parser.add_argument("--save-summary-path", type=str, default=None, help="Path to save summary.json")
    return parser.parse_args()


def main():
    args = parse_args()
    _, summary = build_and_save_twibot22_full_graph(
        TwiBot22FullPaths(
            raw_data_dir=args.raw_data_dir,
            save_graph_path=args.save_graph_path,
            save_summary_path=args.save_summary_path,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

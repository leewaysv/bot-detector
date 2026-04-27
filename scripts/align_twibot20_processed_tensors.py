"""
Align processed user tensors to the official full-graph user order.
"""

import argparse
import json
import os
import sys

import torch


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.twibot20_full_loader import (
    align_tensor_by_user_ids,
    infer_default_user_id_map_path,
    load_user_id_index_map,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Align processed TwiBot-20 tensors to full-graph user ids")
    parser.add_argument("--graph-path", type=str, required=True)
    parser.add_argument("--processed-user-dir", type=str, required=True)
    parser.add_argument("--user-id-map-path", type=str, default=None)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--tensor-names", nargs="+", default=["des_tensor.pt", "tweets_tensor.pt"])
    return parser.parse_args()


def main():
    args = parse_args()
    graph = torch.load(args.graph_path)
    graph_user_ids = list(graph["user"].raw_id)

    user_id_map_path = args.user_id_map_path or infer_default_user_id_map_path(args.processed_user_dir)
    if user_id_map_path is None:
        raise FileNotFoundError("No user id map found under processed dir: {}".format(args.processed_user_dir))

    processed_user_id_to_idx = load_user_id_index_map(user_id_map_path)
    os.makedirs(args.save_dir, exist_ok=True)

    report = {
        "graph_path": args.graph_path,
        "processed_user_dir": args.processed_user_dir,
        "user_id_map_path": user_id_map_path,
        "num_graph_users": len(graph_user_ids),
        "tensors": {},
    }

    for tensor_name in args.tensor_names:
        source_path = os.path.join(args.processed_user_dir, tensor_name)
        if not os.path.exists(source_path):
            report["tensors"][tensor_name] = {
                "status": "missing_source",
                "source_path": source_path,
            }
            continue

        tensor = torch.load(source_path)
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.tensor(tensor)
        tensor = tensor.float()
        aligned_tensor, stats = align_tensor_by_user_ids(graph_user_ids, tensor, processed_user_id_to_idx)

        save_name = "aligned_{}".format(tensor_name)
        save_path = os.path.join(args.save_dir, save_name)
        torch.save(aligned_tensor, save_path)

        report["tensors"][tensor_name] = {
            "status": "aligned",
            "source_path": source_path,
            "save_path": save_path,
            "source_shape": list(tensor.shape),
            "aligned_shape": list(aligned_tensor.shape),
            "alignment": stats,
        }

    report_path = os.path.join(args.save_dir, "alignment_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

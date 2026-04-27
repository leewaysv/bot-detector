"""
Stage-2 training entry for CACL-E-Full.

This stage restores the core sampled-subgraph training protocol:

1. NeighborLoader-based heterogeneous neighborhood sampling
2. community-focused subgraph training
3. supervised + dual-view contrastive optimization
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.subgraph_sampling import CommunitySubgraphDataset, LOUVAIN_AVAILABLE, augment_subgraph, create_neighbor_loaders
from data.twibot20_full_loader import (
    TwiBot20FullPaths,
    build_and_save_twibot20_full_graph,
    load_full_graph_with_features,
)
from models.contrastive_utils import (
    SampledInfoNCELoss,
    compute_cross_view_alignment_loss,
    compute_hard_sample_cross_view_loss,
)
from models.hetero_encoder import create_stage1_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train CACL-E-Full stage2 with sampled community subgraphs")
    parser.add_argument("--raw-data-dir", type=str, required=True)
    parser.add_argument("--graph-path", type=str, default=None)
    parser.add_argument("--build-graph-if-missing", type=int, default=1)
    parser.add_argument("--processed-user-dir", type=str, default=None)
    parser.add_argument("--processed-user-id-map-path", type=str, default=None)
    parser.add_argument("--processed-des-path", type=str, default=None)
    parser.add_argument("--processed-tweet-path", type=str, default=None)
    parser.add_argument("--tweet-node-dim", type=int, default=32)
    parser.add_argument("--conv-type", type=str, default="sage", choices=["sage", "gat", "hgt"])
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--out-dim", type=int, default=128)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--feature-dropout", type=float, default=0.3)
    parser.add_argument("--gnn-dropout", type=float, default=0.3)
    parser.add_argument("--cls-dropout", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-5)
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--contrastive-sample-size", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--train-num-neighbors", type=str, default="50x2")
    parser.add_argument("--eval-num-neighbors", type=str, default="25x2")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--persistent-workers", type=int, default=0)
    parser.add_argument("--user-drop-rate", type=float, default=0.2)
    parser.add_argument("--tweet-drop-rate", type=float, default=0.1)
    parser.add_argument("--edge-drop-rate", type=float, default=0.15)
    parser.add_argument("--use-community-split", type=int, default=1)
    parser.add_argument("--train-mode", type=str, default="community", choices=["community", "matched", "matched_hard"])
    parser.add_argument("--hard-negative-topk", type=int, default=16)
    parser.add_argument("--hard-negative-margin", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001)
    parser.add_argument("--selection-metric", type=str, default="macro_f1", choices=["macro_f1", "binary_f1", "mcc", "acc"])
    parser.add_argument("--save-path", type=str, default="best_cacle_full_stage2.pt")
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_graph(args):
    graph_path = args.graph_path
    if graph_path is None:
        graph_path = os.path.join(ROOT_DIR, "artifacts", "twibot20_full_graph.pt")

    if os.path.exists(graph_path):
        return graph_path

    if not bool(args.build_graph_if_missing):
        raise FileNotFoundError("Graph file not found and auto-build disabled: {}".format(graph_path))

    summary_path = os.path.splitext(graph_path)[0] + "_summary.json"
    os.makedirs(os.path.dirname(graph_path), exist_ok=True)
    _, summary = build_and_save_twibot20_full_graph(
        TwiBot20FullPaths(
            raw_data_dir=args.raw_data_dir,
            save_graph_path=graph_path,
            save_summary_path=summary_path,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return graph_path


def build_model_config(graph, args):
    return {
        "metadata": graph.metadata(),
        "num_prop_dim": int(graph["user"].num_prop.size(1)),
        "cat_prop_dim": int(graph["user"].cat_prop.size(1)),
        "des_dim": int(graph["user"].des_emb.size(1)),
        "tweet_dim": int(graph["user"].tweet_emb.size(1)),
        "tweet_node_dim": int(graph["tweet"].x.size(1)),
        "hidden_dim": args.hidden_dim,
        "out_dim": args.out_dim,
        "proj_dim": args.proj_dim,
        "num_layers": args.num_layers,
        "heads": args.heads,
        "conv_type": args.conv_type,
        "feature_dropout": args.feature_dropout,
        "gnn_dropout": args.gnn_dropout,
        "cls_dropout": args.cls_dropout,
    }


def _collect_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    try:
        binary_f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    except TypeError:
        binary_f1 = f1_score(y_true, y_pred, average="binary")
        macro_f1 = f1_score(y_true, y_pred, average="macro")
    mcc = matthews_corrcoef(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "acc": acc,
        "binary_f1": binary_f1,
        "macro_f1": macro_f1,
        "mcc": mcc,
        "cm": cm.tolist(),
    }


def train_one_epoch(model, dataset, optimizer, contrastive_loss_fn, class_weights, device, args):
    model.train()
    total_loss = 0.0
    total_cls = 0.0
    total_cl = 0.0
    num_steps = 0

    for subgraph in dataset.iter_subgraphs():
        subgraph = subgraph.to(device)
        aug1 = augment_subgraph(subgraph, args.user_drop_rate, args.tweet_drop_rate, args.edge_drop_rate).to(device)
        aug2 = augment_subgraph(subgraph, args.user_drop_rate, args.tweet_drop_rate, args.edge_drop_rate).to(device)

        optimizer.zero_grad()
        logits1, proj1, _ = model(aug1)
        _, proj2, _ = model(aug2)

        batch_mask = subgraph["user"].batch_mask.to(device)
        labels = subgraph["user"].node_label.to(device)
        loss_cls = F.cross_entropy(logits1[batch_mask], labels[batch_mask], weight=class_weights)
        loss_cl = contrastive_loss_fn(proj1, proj2, batch_mask)
        loss = loss_cls + args.contrastive_weight * loss_cl
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_cls += loss_cls.item()
        total_cl += loss_cl.item()
        num_steps += 1

    if num_steps == 0:
        return {"loss": 0.0, "cls": 0.0, "cl": 0.0, "steps": 0}
    return {
        "loss": total_loss / num_steps,
        "cls": total_cls / num_steps,
        "cl": total_cl / num_steps,
        "steps": num_steps,
    }


def train_one_epoch_matched(model, dataset, optimizer, class_weights, device, args):
    model.train()
    total_loss = 0.0
    total_cls = 0.0
    total_cl = 0.0
    num_steps = 0

    for subgraph_a, subgraph_b in dataset.iter_matched_pairs():
        subgraph_a = subgraph_a.to(device)
        subgraph_b = subgraph_b.to(device)

        aug_a1 = augment_subgraph(subgraph_a, args.user_drop_rate, args.tweet_drop_rate, args.edge_drop_rate).to(device)
        aug_a2 = augment_subgraph(subgraph_a, args.user_drop_rate, args.tweet_drop_rate, args.edge_drop_rate).to(device)
        aug_b1 = augment_subgraph(subgraph_b, args.user_drop_rate, args.tweet_drop_rate, args.edge_drop_rate).to(device)
        aug_b2 = augment_subgraph(subgraph_b, args.user_drop_rate, args.tweet_drop_rate, args.edge_drop_rate).to(device)

        optimizer.zero_grad()
        logits_a1, proj_a1, _ = model(aug_a1)
        _, proj_a2, _ = model(aug_a2)
        logits_b1, proj_b1, _ = model(aug_b1)
        _, proj_b2, _ = model(aug_b2)

        mask_a = subgraph_a["user"].batch_mask.to(device)
        mask_b = subgraph_b["user"].batch_mask.to(device)
        labels_a = subgraph_a["user"].node_label.to(device)
        labels_b = subgraph_b["user"].node_label.to(device)

        loss_cls_a = F.cross_entropy(logits_a1[mask_a], labels_a[mask_a], weight=class_weights)
        loss_cls_b = F.cross_entropy(logits_b1[mask_b], labels_b[mask_b], weight=class_weights)
        loss_cls = 0.5 * (loss_cls_a + loss_cls_b)
        if args.train_mode == "matched_hard":
            loss_cl = compute_hard_sample_cross_view_loss(
                proj_a1,
                proj_a2,
                proj_b1,
                proj_b2,
                mask_a,
                mask_b,
                tau=args.tau,
                max_samples=args.contrastive_sample_size,
                topk=args.hard_negative_topk,
                margin=args.hard_negative_margin,
            )
        else:
            loss_cl = compute_cross_view_alignment_loss(
                proj_a1,
                proj_a2,
                proj_b1,
                proj_b2,
                mask_a,
                mask_b,
                tau=args.tau,
                max_samples=args.contrastive_sample_size,
            )
        loss = loss_cls + args.contrastive_weight * loss_cl
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_cls += loss_cls.item()
        total_cl += loss_cl.item()
        num_steps += 1

    if num_steps == 0:
        fallback_loss_fn = SampledInfoNCELoss(tau=args.tau, max_samples=args.contrastive_sample_size)
        return train_one_epoch(model, dataset, optimizer, fallback_loss_fn, class_weights, device, args)
    return {
        "loss": total_loss / num_steps,
        "cls": total_cls / num_steps,
        "cl": total_cl / num_steps,
        "steps": num_steps,
    }


@torch.no_grad()
def evaluate_sampled(model, dataset, device):
    model.eval()
    labels_all = []
    preds_all = []

    for subgraph in dataset.iter_subgraphs():
        subgraph = subgraph.to(device)
        logits, _, _ = model(subgraph)
        batch_mask = subgraph["user"].batch_mask
        labels = subgraph["user"].node_label[batch_mask].detach().cpu()
        preds = logits[batch_mask].argmax(dim=1).detach().cpu()
        if labels.numel() > 0:
            labels_all.append(labels)
            preds_all.append(preds)

    if not labels_all:
        return {
            "acc": 0.0,
            "binary_f1": 0.0,
            "macro_f1": 0.0,
            "mcc": 0.0,
            "cm": [[0, 0], [0, 0]],
        }
    y_true = torch.cat(labels_all).numpy()
    y_pred = torch.cat(preds_all).numpy()
    return _collect_metrics(y_true, y_pred)


def main():
    args = parse_args()
    set_seed(args.seed)

    graph_path = ensure_graph(args)
    graph, feature_summary = load_full_graph_with_features(
        graph_path=graph_path,
        raw_data_dir=args.raw_data_dir,
        processed_user_dir=args.processed_user_dir,
        processed_user_id_map_path=args.processed_user_id_map_path,
        processed_des_path=args.processed_des_path,
        processed_tweet_path=args.processed_tweet_path,
        tweet_node_dim=args.tweet_node_dim,
    )
    print(json.dumps(feature_summary, ensure_ascii=False, indent=2))
    if bool(args.use_community_split) and not LOUVAIN_AVAILABLE:
        print("[!] Warning: python-louvain is not available. Stage2 will fall back to single-community subgraphs.")

    train_loader, val_loader, test_loader = create_neighbor_loaders(
        graph,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        train_num_neighbors=args.train_num_neighbors,
        eval_num_neighbors=args.eval_num_neighbors,
        num_workers=args.num_workers,
        persistent_workers=bool(args.persistent_workers),
    )
    train_dataset = CommunitySubgraphDataset(train_loader, use_community_split=bool(args.use_community_split))
    val_dataset = CommunitySubgraphDataset(val_loader, use_community_split=False)
    test_dataset = CommunitySubgraphDataset(test_loader, use_community_split=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_stage1_model(build_model_config(graph, args)).to(device)
    contrastive_loss_fn = SampledInfoNCELoss(tau=args.tau, max_samples=args.contrastive_sample_size)

    train_labels = graph["user"].node_label[graph["user"].train_mask]
    num_human = int((train_labels == 0).sum().item())
    num_bot = int((train_labels == 1).sum().item())
    total_train = max(num_human + num_bot, 1)
    class_weights = torch.tensor(
        [
            total_train / max(2 * num_human, 1),
            total_train / max(2 * num_bot, 1),
        ],
        dtype=torch.float,
        device=device,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_score = float("-inf")
    best_state = None
    best_metrics = None
    no_improve_steps = 0

    for epoch in range(args.epochs):
        if args.train_mode in {"matched", "matched_hard"}:
            train_stats = train_one_epoch_matched(model, train_dataset, optimizer, class_weights, device, args)
        else:
            train_stats = train_one_epoch(model, train_dataset, optimizer, contrastive_loss_fn, class_weights, device, args)
        should_eval = ((epoch + 1) % args.eval_every == 0) or epoch == 0 or (epoch + 1 == args.epochs)
        if not should_eval:
            continue

        val_metrics = evaluate_sampled(model, val_dataset, device)
        test_metrics = evaluate_sampled(model, test_dataset, device)
        scheduler.step(val_metrics[args.selection_metric])

        current_score = val_metrics[args.selection_metric]
        if current_score > best_score + args.early_stop_min_delta:
            best_score = current_score
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "epoch": epoch + 1,
                "selection_metric": args.selection_metric,
                "selection_score": current_score,
                "train": train_stats,
                "val": val_metrics,
                "test": test_metrics,
                "feature_summary": feature_summary,
            }
            no_improve_steps = 0
        else:
            no_improve_steps += 1

        if ((epoch + 1) % 5 == 0) or epoch == 0 or (epoch + 1 == args.epochs):
            print("Epoch {}/{}".format(epoch + 1, args.epochs))
            print(
                "  Train Loss: {:.4f} (cls={:.4f}, cl={:.4f}, steps={})".format(
                    train_stats["loss"], train_stats["cls"], train_stats["cl"], train_stats["steps"]
                )
            )
            print(
                "  Val Acc/BinaryF1/MacroF1/MCC: {:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
                    val_metrics["acc"], val_metrics["binary_f1"], val_metrics["macro_f1"], val_metrics["mcc"]
                )
            )
            print(
                "  Test Acc/BinaryF1/MacroF1/MCC: {:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
                    test_metrics["acc"], test_metrics["binary_f1"], test_metrics["macro_f1"], test_metrics["mcc"]
                )
            )
            print("  Early-stop tracker: {}/{}".format(no_improve_steps, args.early_stop_patience))

        if args.early_stop_patience > 0 and no_improve_steps >= args.early_stop_patience:
            print("Early stopping triggered at epoch {}".format(epoch + 1))
            break

    if best_state is not None:
        torch.save(
            {
                "model_state_dict": best_state,
                "args": vars(args),
                "best_metrics": best_metrics,
            },
            args.save_path,
        )

    print("=" * 50)
    print("Stage-2 Training Complete")
    print("=" * 50)
    if best_metrics is not None:
        print("Best Epoch: {}".format(best_metrics["epoch"]))
        print(
            "Best Val Acc/BinaryF1/MacroF1/MCC: {:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
                best_metrics["val"]["acc"],
                best_metrics["val"]["binary_f1"],
                best_metrics["val"]["macro_f1"],
                best_metrics["val"]["mcc"],
            )
        )
        print(
            "Best Test Acc/BinaryF1/MacroF1/MCC: {:.4f}/{:.4f}/{:.4f}/{:.4f}".format(
                best_metrics["test"]["acc"],
                best_metrics["test"]["binary_f1"],
                best_metrics["test"]["macro_f1"],
                best_metrics["test"]["mcc"],
            )
        )
        print("Model saved to: {}".format(args.save_path))


if __name__ == "__main__":
    main()

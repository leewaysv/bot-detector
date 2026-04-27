"""
Stage-3 training entry for CACL-E-Full.

This stage introduces a trainable community detector that:

1. reconstructs user-user adjacency
2. derives communities from learned user embeddings
3. injects enhanced user-user edges into community subgraph training
4. jointly optimizes community loss and downstream detection loss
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

from data.subgraph_sampling import (
    augment_subgraph,
    build_partition_subgraphs,
    create_neighbor_loaders,
    extract_user_user_edge_index,
    mark_batch_users,
)
from data.twibot20_full_loader import (
    TwiBot20FullPaths,
    build_and_save_twibot20_full_graph,
    load_full_graph_with_features,
)
from models.contrastive_utils import (
    SampledInfoNCELoss,
    compute_node_difficulty_scores,
    compute_node_hard_mining_loss,
)
from models.hetero_encoder import create_stage1_model
from models.trainable_community_detector import create_trainable_community_detector


def parse_args():
    parser = argparse.ArgumentParser(description="Train CACL-E-Full stage3 with trainable community detector")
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
    parser.add_argument("--community-hidden-dim", type=int, default=128)
    parser.add_argument("--community-out-dim", type=int, default=64)
    parser.add_argument("--community-gamma", type=float, default=1.0)
    parser.add_argument("--community-beta", type=float, default=0.05)
    parser.add_argument("--community-dropout", type=float, default=0.2)
    parser.add_argument("--community-loss-weight", type=float, default=0.2)
    parser.add_argument("--max-communities", type=int, default=16)
    parser.add_argument("--new-edge-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-model", type=float, default=8e-4)
    parser.add_argument("--lr-community", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-5)
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--hard-loss-weight", type=float, default=0.0)
    parser.add_argument("--hard-topk", type=int, default=16)
    parser.add_argument("--hard-margin", type=float, default=0.2)
    parser.add_argument("--hard-sample-size", type=int, default=256)
    parser.add_argument("--hard-warmup-epochs", type=int, default=8)
    parser.add_argument("--hard-community-prior", type=float, default=0.5)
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
    parser.add_argument("--hard-aware-augment", type=int, default=1)
    parser.add_argument("--hard-augment-warmup-epochs", type=int, default=3)
    parser.add_argument("--hard-preserve-rate", type=float, default=0.7)
    parser.add_argument("--easy-augment-scale", type=float, default=0.5)
    parser.add_argument("--same-community-preserve", type=float, default=0.25)
    parser.add_argument("--cross-community-penalty", type=float, default=0.15)
    parser.add_argument("--use-community-dual-view", type=int, default=1)
    parser.add_argument("--intra-view-drop-rate", type=float, default=0.1)
    parser.add_argument("--inter-view-drop-rate", type=float, default=0.4)
    parser.add_argument("--difficulty-misclassified-bonus", type=float, default=0.25)
    parser.add_argument("--difficulty-boundary-bonus", type=float, default=0.15)
    parser.add_argument("--difficulty-community-boundary-bonus", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001)
    parser.add_argument("--selection-metric", type=str, default="macro_f1", choices=["macro_f1", "binary_f1", "mcc", "acc"])
    parser.add_argument("--save-path", type=str, default="best_cacle_full_stage3.pt")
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
        "community_hidden_dim": args.community_hidden_dim,
        "community_out_dim": args.community_out_dim,
        "community_gamma": args.community_gamma,
        "community_beta": args.community_beta,
        "community_dropout": args.community_dropout,
        "max_communities": args.max_communities,
        "new_edge_ratio": args.new_edge_ratio,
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


@torch.no_grad()
def estimate_subgraph_user_difficulty(model, subgraph, args):
    if not bool(args.hard_aware_augment):
        return None

    was_training = model.training
    model.eval()
    logits, _, _ = model(subgraph)
    if was_training:
        model.train()

    labels = subgraph["user"].node_label
    community_ids = subgraph["user"].community_id if hasattr(subgraph["user"], "community_id") else None
    user_edge_index = extract_user_user_edge_index(subgraph)
    return compute_node_difficulty_scores(
        logits=logits,
        labels=labels,
        community_ids=community_ids,
        user_edge_index=user_edge_index,
        misclassified_bonus=args.difficulty_misclassified_bonus,
        boundary_bonus=args.difficulty_boundary_bonus,
        community_boundary_bonus=args.difficulty_community_boundary_bonus,
        normalize=True,
    )


def train_one_epoch(model, community_detector, loader, optimizer_model, optimizer_cd, contrastive_loss_fn, class_weights, device, args, epoch):
    model.train()
    community_detector.train()
    total_loss = 0.0
    total_cls = 0.0
    total_cl = 0.0
    total_cd = 0.0
    total_hard = 0.0
    total_aug_hardness = 0.0
    num_steps = 0

    if args.hard_loss_weight > 0:
        hard_scale = args.hard_loss_weight * min(1.0, float(epoch + 1) / max(args.hard_warmup_epochs, 1))
    else:
        hard_scale = 0.0

    for sampled_graph in loader:
        sampled_graph = mark_batch_users(sampled_graph)
        sampled_graph_cpu = sampled_graph
        sampled_graph = sampled_graph.to(device)
        cd_output = community_detector(sampled_graph)
        subgraphs = build_partition_subgraphs(
            sampled_graph_cpu,
            cd_output["partition"],
            enhanced_user_edge_index=cd_output["enhanced_edge_index"].detach().cpu(),
        )
        if not subgraphs:
            continue

        optimizer_model.zero_grad()
        optimizer_cd.zero_grad()

        cd_loss_term = cd_output["loss"] * args.community_loss_weight
        subgraph_loss_terms = []
        subgraph_cls_values = []
        subgraph_cl_values = []
        subgraph_hard_values = []
        subgraph_aug_hardness = []
        for subgraph in subgraphs:
            subgraph = subgraph.to(device)
            if bool(args.hard_aware_augment) and epoch + 1 >= args.hard_augment_warmup_epochs:
                user_hardness = estimate_subgraph_user_difficulty(model, subgraph, args)
            else:
                user_hardness = None

            aug1 = augment_subgraph(
                subgraph,
                args.user_drop_rate,
                args.tweet_drop_rate,
                args.edge_drop_rate,
                user_hardness=user_hardness,
                hard_aware=bool(args.hard_aware_augment) and user_hardness is not None,
                hard_preserve_rate=args.hard_preserve_rate,
                easy_augment_scale=args.easy_augment_scale,
                same_community_bonus=args.same_community_preserve,
                cross_community_penalty=args.cross_community_penalty,
                community_view="view1" if bool(args.use_community_dual_view) else None,
                intra_view_drop_rate=args.intra_view_drop_rate,
                inter_view_drop_rate=args.inter_view_drop_rate,
            ).to(device)
            aug2 = augment_subgraph(
                subgraph,
                args.user_drop_rate,
                args.tweet_drop_rate,
                args.edge_drop_rate,
                user_hardness=user_hardness,
                hard_aware=bool(args.hard_aware_augment) and user_hardness is not None,
                hard_preserve_rate=args.hard_preserve_rate,
                easy_augment_scale=args.easy_augment_scale,
                same_community_bonus=args.same_community_preserve,
                cross_community_penalty=args.cross_community_penalty,
                community_view="view2" if bool(args.use_community_dual_view) else None,
                intra_view_drop_rate=args.intra_view_drop_rate,
                inter_view_drop_rate=args.inter_view_drop_rate,
            ).to(device)

            logits1, proj1, _ = model(aug1)
            _, proj2, _ = model(aug2)

            batch_mask = subgraph["user"].batch_mask.to(device)
            labels = subgraph["user"].node_label.to(device)
            loss_cls = F.cross_entropy(logits1[batch_mask], labels[batch_mask], weight=class_weights)
            loss_cl = contrastive_loss_fn(proj1, proj2, batch_mask)
            if hard_scale > 0:
                community_ids = subgraph["user"].community_id.to(device) if hasattr(subgraph["user"], "community_id") else None
                user_repr = 0.5 * (proj1 + proj2)
                loss_hard = compute_node_hard_mining_loss(
                    embeddings=user_repr,
                    logits=logits1,
                    labels=labels,
                    mask=batch_mask,
                    community_ids=community_ids,
                    topk=args.hard_topk,
                    margin=args.hard_margin,
                    max_samples=args.hard_sample_size,
                    community_prior=args.hard_community_prior,
                )
            else:
                loss_hard = loss_cls.new_tensor(0.0)

            subgraph_loss_terms.append(loss_cls + args.contrastive_weight * loss_cl + hard_scale * loss_hard)
            subgraph_cls_values.append(loss_cls.item())
            subgraph_cl_values.append(loss_cl.item())
            subgraph_hard_values.append(loss_hard.item())
            if user_hardness is not None:
                batch_hardness = user_hardness[batch_mask]
                if batch_hardness.numel() > 0:
                    subgraph_aug_hardness.append(float(batch_hardness.mean().item()))

        if not subgraph_loss_terms:
            continue

        detect_loss = torch.stack(subgraph_loss_terms).mean()
        total_step_loss = detect_loss + cd_loss_term
        total_step_loss.backward()
        optimizer_model.step()
        optimizer_cd.step()

        total_loss += total_step_loss.item()
        total_cls += sum(subgraph_cls_values) / max(len(subgraph_cls_values), 1)
        total_cl += sum(subgraph_cl_values) / max(len(subgraph_cl_values), 1)
        total_cd += cd_loss_term.item()
        total_hard += (sum(subgraph_hard_values) / max(len(subgraph_hard_values), 1)) * hard_scale
        total_aug_hardness += sum(subgraph_aug_hardness) / max(len(subgraph_aug_hardness), 1)
        num_steps += 1

    if num_steps == 0:
        return {"loss": 0.0, "cls": 0.0, "cl": 0.0, "cd": 0.0, "hard": 0.0, "aug_hardness": 0.0, "steps": 0}
    return {
        "loss": total_loss / num_steps,
        "cls": total_cls / num_steps,
        "cl": total_cl / num_steps,
        "cd": total_cd / num_steps,
        "hard": total_hard / num_steps,
        "aug_hardness": total_aug_hardness / num_steps,
        "steps": num_steps,
    }


@torch.no_grad()
def evaluate_with_detector(model, community_detector, loader, device):
    model.eval()
    community_detector.eval()
    labels_all = []
    preds_all = []

    for sampled_graph in loader:
        sampled_graph = mark_batch_users(sampled_graph)
        sampled_graph_cpu = sampled_graph
        sampled_graph = sampled_graph.to(device)
        cd_output = community_detector(sampled_graph)
        subgraphs = build_partition_subgraphs(
            sampled_graph_cpu,
            cd_output["partition"],
            enhanced_user_edge_index=cd_output["enhanced_edge_index"].detach().cpu(),
        )
        for subgraph in subgraphs:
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

    train_loader, val_loader, test_loader = create_neighbor_loaders(
        graph,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        train_num_neighbors=args.train_num_neighbors,
        eval_num_neighbors=args.eval_num_neighbors,
        num_workers=args.num_workers,
        persistent_workers=bool(args.persistent_workers),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = build_model_config(graph, args)
    model = create_stage1_model(config).to(device)
    community_detector = create_trainable_community_detector(config).to(device)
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

    optimizer_model = torch.optim.Adam(model.parameters(), lr=args.lr_model, weight_decay=args.weight_decay)
    optimizer_cd = torch.optim.Adam(community_detector.parameters(), lr=args.lr_community, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_model, mode="max", factor=0.5, patience=4)

    best_score = float("-inf")
    best_state = None
    best_metrics = None
    no_improve_steps = 0

    for epoch in range(args.epochs):
        train_stats = train_one_epoch(
            model,
            community_detector,
            train_loader,
            optimizer_model,
            optimizer_cd,
            contrastive_loss_fn,
            class_weights,
            device,
            args,
            epoch,
        )
        should_eval = ((epoch + 1) % args.eval_every == 0) or epoch == 0 or (epoch + 1 == args.epochs)
        if not should_eval:
            continue

        val_metrics = evaluate_with_detector(model, community_detector, val_loader, device)
        test_metrics = evaluate_with_detector(model, community_detector, test_loader, device)
        scheduler.step(val_metrics[args.selection_metric])

        current_score = val_metrics[args.selection_metric]
        if current_score > best_score + args.early_stop_min_delta:
            best_score = current_score
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "community_detector": copy.deepcopy(community_detector.state_dict()),
            }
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
                "  Train Loss: {:.4f} (cls={:.4f}, cl={:.4f}, cd={:.4f}, hard={:.4f}, steps={})".format(
                    train_stats["loss"], train_stats["cls"], train_stats["cl"], train_stats["cd"], train_stats["hard"], train_stats["steps"]
                )
            )
            print("  Hard-aware Aug Mean Difficulty: {:.4f}".format(train_stats["aug_hardness"]))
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
                "model_state_dict": best_state["model"],
                "community_detector_state_dict": best_state["community_detector"],
                "args": vars(args),
                "best_metrics": best_metrics,
            },
            args.save_path,
        )

    print("=" * 50)
    print("Stage-3 Training Complete")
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

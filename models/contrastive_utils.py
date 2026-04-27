"""
Contrastive helpers for CACL-E-Full stage2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SampledInfoNCELoss(nn.Module):
    def __init__(self, tau=0.5, max_samples=512):
        super().__init__()
        self.tau = tau
        self.max_samples = max_samples

    def _sample_indices(self, mask):
        indices = torch.where(mask)[0]
        if self.max_samples is None or indices.numel() <= self.max_samples:
            return indices
        perm = torch.randperm(indices.numel(), device=indices.device)[: self.max_samples]
        return indices[perm]

    def forward(self, emb1, emb2, mask):
        sampled_indices = self._sample_indices(mask)
        if sampled_indices.numel() <= 1:
            return emb1.new_tensor(0.0)

        z1 = F.normalize(emb1[sampled_indices], dim=1)
        z2 = F.normalize(emb2[sampled_indices], dim=1)
        logits_12 = torch.matmul(z1, z2.t()) / self.tau
        logits_21 = torch.matmul(z2, z1.t()) / self.tau
        targets = torch.arange(z1.size(0), device=z1.device)
        loss_12 = F.cross_entropy(logits_12, targets)
        loss_21 = F.cross_entropy(logits_21, targets)
        return 0.5 * (loss_12 + loss_21)


def sample_mask_indices(mask, max_samples=None):
    indices = torch.where(mask)[0]
    if max_samples is None or indices.numel() <= max_samples:
        return indices
    perm = torch.randperm(indices.numel(), device=indices.device)[: max_samples]
    return indices[perm]


def compute_node_difficulty_scores(
    logits,
    labels,
    community_ids=None,
    user_edge_index=None,
    misclassified_bonus=0.25,
    boundary_bonus=0.15,
    community_boundary_bonus=0.1,
    normalize=True,
):
    probs = F.softmax(logits, dim=1)
    num_classes = probs.size(1)
    valid_label_mask = (labels >= 0) & (labels < num_classes)

    # Context nodes inside sampled subgraphs may not always carry a valid
    # supervised label. For those nodes we fall back to prediction uncertainty
    # instead of indexing by an invalid class id.
    pred_confidence = probs.max(dim=1).values
    hardness = 1.0 - pred_confidence

    if bool(valid_label_mask.any()):
        valid_indices = torch.where(valid_label_mask)[0]
        true_prob = probs[valid_indices].gather(1, labels[valid_indices].view(-1, 1)).view(-1)
        hardness[valid_indices] = 1.0 - true_prob

        pred = probs.argmax(dim=1)
        hardness[valid_indices] = hardness[valid_indices] + misclassified_bonus * (
            pred[valid_indices] != labels[valid_indices]
        ).float()

    if user_edge_index is not None and user_edge_index.numel() > 0:
        src = user_edge_index[0]
        dst = user_edge_index[1]
        num_nodes = logits.size(0)

        neighbor_total = torch.zeros(num_nodes, device=logits.device)
        disagree_total = torch.zeros(num_nodes, device=logits.device)

        ones = torch.ones(src.size(0), device=logits.device)
        neighbor_total.index_add_(0, src, ones)
        valid_edge_mask = valid_label_mask[src] & valid_label_mask[dst]
        label_disagree = torch.zeros(src.size(0), device=logits.device)
        label_disagree[valid_edge_mask] = (labels[src[valid_edge_mask]] != labels[dst[valid_edge_mask]]).float()
        disagree_total.index_add_(0, src, label_disagree)
        label_boundary_ratio = disagree_total / neighbor_total.clamp(min=1.0)
        hardness = hardness + boundary_bonus * label_boundary_ratio

        if community_ids is not None:
            cross_comm_total = torch.zeros(num_nodes, device=logits.device)
            cross_comm_total.index_add_(0, src, (community_ids[src] != community_ids[dst]).float())
            community_boundary_ratio = cross_comm_total / neighbor_total.clamp(min=1.0)
            hardness = hardness + community_boundary_bonus * community_boundary_ratio

    hardness = hardness.clamp(min=0.0)
    if normalize and hardness.numel() > 1:
        min_value = hardness.min()
        max_value = hardness.max()
        if float((max_value - min_value).abs().item()) > 1e-8:
            hardness = (hardness - min_value) / (max_value - min_value)
        else:
            hardness = torch.zeros_like(hardness)
    else:
        hardness = hardness.clamp(max=1.0)

    return hardness.detach()


def compute_pairwise_contrastive_loss(emb_a1, emb_a2, emb_b1, emb_b2, mask_a, mask_b, tau=0.5, max_samples=256):
    loss_fn = SampledInfoNCELoss(tau=tau, max_samples=max_samples)
    loss_a = loss_fn(emb_a1, emb_a2, mask_a)
    loss_b = loss_fn(emb_b1, emb_b2, mask_b)
    return 0.5 * (loss_a + loss_b)


def compute_cross_view_alignment_loss(
    emb_a1,
    emb_a2,
    emb_b1,
    emb_b2,
    mask_a,
    mask_b,
    tau=0.5,
    max_samples=256,
):
    loss_fn = SampledInfoNCELoss(tau=tau, max_samples=max_samples)
    intra_loss = compute_pairwise_contrastive_loss(emb_a1, emb_a2, emb_b1, emb_b2, mask_a, mask_b, tau=tau, max_samples=max_samples)

    idx_a = loss_fn._sample_indices(mask_a)
    idx_b = loss_fn._sample_indices(mask_b)
    if idx_a.numel() == 0 or idx_b.numel() == 0:
        return intra_loss

    za = F.normalize(0.5 * (emb_a1[idx_a] + emb_a2[idx_a]), dim=1)
    zb = F.normalize(0.5 * (emb_b1[idx_b] + emb_b2[idx_b]), dim=1)
    sim_ab = torch.matmul(za, zb.t()) / tau
    sim_ba = torch.matmul(zb, za.t()) / tau

    target_ab = sim_ab.argmax(dim=1)
    target_ba = sim_ba.argmax(dim=1)
    cross_loss_ab = F.cross_entropy(sim_ab, target_ab)
    cross_loss_ba = F.cross_entropy(sim_ba, target_ba)
    return intra_loss + 0.5 * (cross_loss_ab + cross_loss_ba)


def compute_hard_sample_cross_view_loss(
    emb_a1,
    emb_a2,
    emb_b1,
    emb_b2,
    mask_a,
    mask_b,
    tau=0.5,
    max_samples=256,
    topk=16,
    margin=0.2,
):
    intra_loss = compute_pairwise_contrastive_loss(
        emb_a1,
        emb_a2,
        emb_b1,
        emb_b2,
        mask_a,
        mask_b,
        tau=tau,
        max_samples=max_samples,
    )

    idx_a = sample_mask_indices(mask_a, max_samples=max_samples)
    idx_b = sample_mask_indices(mask_b, max_samples=max_samples)
    if idx_a.numel() == 0 or idx_b.numel() == 0:
        return intra_loss

    za = F.normalize(0.5 * (emb_a1[idx_a] + emb_a2[idx_a]), dim=1)
    zb = F.normalize(0.5 * (emb_b1[idx_b] + emb_b2[idx_b]), dim=1)

    proto_a = F.normalize(za.mean(dim=0, keepdim=True), dim=1)
    proto_b = F.normalize(zb.mean(dim=0, keepdim=True), dim=1)

    positive_sim = torch.sum(proto_a * proto_b, dim=1).mean()

    neg_a = torch.matmul(za, proto_a.t()).view(-1)
    neg_b = torch.matmul(zb, proto_b.t()).view(-1)
    if neg_a.numel() > 0:
        neg_a = torch.topk(neg_a, k=min(topk, neg_a.numel())).values.mean()
    else:
        neg_a = positive_sim.new_tensor(0.0)
    if neg_b.numel() > 0:
        neg_b = torch.topk(neg_b, k=min(topk, neg_b.numel())).values.mean()
    else:
        neg_b = positive_sim.new_tensor(0.0)

    hard_loss = 0.5 * (
        F.relu(margin + neg_a - positive_sim) +
        F.relu(margin + neg_b - positive_sim)
    )

    sim_ab = torch.matmul(za, zb.t()) / tau
    target_ab = sim_ab.argmax(dim=1)
    target_ba = sim_ab.t().argmax(dim=1)
    cross_loss_ab = F.cross_entropy(sim_ab, target_ab)
    cross_loss_ba = F.cross_entropy(sim_ab.t(), target_ba)

    return intra_loss + hard_loss + 0.5 * (cross_loss_ab + cross_loss_ba)


def compute_node_hard_mining_loss(
    embeddings,
    logits,
    labels,
    mask,
    community_ids=None,
    topk=16,
    margin=0.2,
    max_samples=256,
    community_prior=0.5,
):
    sampled_indices = sample_mask_indices(mask, max_samples=max_samples)
    if sampled_indices.numel() <= 1:
        return embeddings.new_tensor(0.0)

    z = F.normalize(embeddings[sampled_indices], dim=1)
    y = labels[sampled_indices]
    logit_sample = logits[sampled_indices]
    valid_label_mask = (y >= 0) & (y < logit_sample.size(1))
    if not bool(valid_label_mask.any()):
        return embeddings.new_tensor(0.0)

    z = z[valid_label_mask]
    y = y[valid_label_mask]
    logit_sample = logit_sample[valid_label_mask]
    sampled_indices = sampled_indices[valid_label_mask]

    if logit_sample.size(1) == 2:
        true_class_prob = F.softmax(logit_sample, dim=1).gather(1, y.view(-1, 1)).view(-1)
        uncertainty = (1.0 - true_class_prob).detach()
    else:
        uncertainty = torch.ones(sampled_indices.numel(), device=z.device)

    sim = torch.matmul(z, z.t())
    diag_mask = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
    same_label = y.unsqueeze(0) == y.unsqueeze(1)
    pos_mask = same_label & ~diag_mask
    neg_mask = (~same_label) & ~diag_mask

    same_comm = None
    if community_ids is not None:
        comm = community_ids[sampled_indices]
        same_comm = comm.unsqueeze(0) == comm.unsqueeze(1)

    losses = []
    weights = []
    for anchor_idx in range(sim.size(0)):
        pos_candidates = pos_mask[anchor_idx]
        neg_candidates = neg_mask[anchor_idx]

        if same_comm is not None:
            preferred_neg = neg_candidates & same_comm[anchor_idx]
            preferred_pos = pos_candidates & (~same_comm[anchor_idx])
            if bool(preferred_neg.any()):
                neg_candidates = preferred_neg
            if bool(preferred_pos.any()):
                pos_candidates = preferred_pos

        if not bool(pos_candidates.any()) or not bool(neg_candidates.any()):
            continue

        pos_values = sim[anchor_idx][pos_candidates]
        neg_values = sim[anchor_idx][neg_candidates]

        pos_topk = min(topk, pos_values.numel())
        neg_topk = min(topk, neg_values.numel())
        if pos_topk <= 0 or neg_topk <= 0:
            continue

        hard_pos = torch.topk(pos_values, k=pos_topk, largest=False).values.mean()
        hard_neg = torch.topk(neg_values, k=neg_topk, largest=True).values.mean()

        loss_i = F.relu(margin + hard_neg - hard_pos)
        if same_comm is not None:
            same_comm_neg_ratio = float((neg_mask[anchor_idx] & same_comm[anchor_idx]).sum().item() > 0)
            diff_comm_pos_ratio = float((pos_mask[anchor_idx] & (~same_comm[anchor_idx])).sum().item() > 0)
            structural_bonus = 1.0 + community_prior * 0.5 * (same_comm_neg_ratio + diff_comm_pos_ratio)
        else:
            structural_bonus = 1.0

        losses.append(loss_i * structural_bonus)
        weights.append(uncertainty[anchor_idx] + 1e-6)

    if not losses:
        return embeddings.new_tensor(0.0)

    loss_tensor = torch.stack(losses)
    weight_tensor = torch.stack(weights)
    return (loss_tensor * weight_tensor).sum() / weight_tensor.sum()

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Reference checks for MoE routing and dispatch tests."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from loguru import logger

from models.common.utility_functions import comp_pcc


def score_activation(logits: torch.Tensor, score_func: str) -> torch.Tensor:
    """Router affinity activation matching the moe_grouped_topk ``score_func`` option.

    "sigmoid" for DeepSeek-V3 / Kimi, "sqrtsoftplus" (== sqrt(softplus(x)), beta=1, threshold=20)
    for DeepSeek-V4.
    """
    if score_func == "sigmoid":
        return torch.sigmoid(logits)
    if score_func == "sqrtsoftplus":
        return torch.sqrt(torch.nn.functional.softplus(logits))
    raise ValueError(f"Unsupported score_func '{score_func}'")


def select_descending(scores, n, stable):
    """Indices of the top ``n`` scores; ``stable`` breaks ties by lowest index."""
    if stable:
        return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :n]
    return torch.topk(scores, n, dim=-1, sorted=True).indices


def grouped_gate_golden_act(
    logits,
    bias,
    route_scale,
    epsilon,
    n_groups,
    summed_experts_per_group,
    topk_groups,
    n_activated_experts,
    score_func="sigmoid",
    stable=False,
):
    """Activation-parametrized port of MoEGate.grouped_gate_golden.

    Identical to the DeepSeek-V3 reference grouped gate (same top-k ordering convention as the
    moe_grouped_topk device op) except the router affinity activation is selectable. With
    ``n_groups == 1`` it collapses to a plain top-k, matching the single-group device path used by
    Kimi and DeepSeek-V4. ``stable=True`` matches the device op's ``stable_sort=True`` contract:
    equal keys are returned lowest-index first, in both the group and the expert selection.
    Returns ``(top_k_indices, scaled_weights)``.
    """
    scores = score_activation(logits, score_func)
    biased_scores = scores + bias

    grouped_scores = biased_scores.reshape(scores.shape[:-1] + (n_groups, scores.shape[-1] // n_groups))
    # Order-independent: only the sum of the top-p group members is used, never their order.
    top_p_experts_scores, _ = torch.topk(grouped_scores, summed_experts_per_group, dim=-1, sorted=True)
    summed_scores = top_p_experts_scores.sum(dim=-1, keepdim=False)

    top_k_groups_indices = select_descending(summed_scores, topk_groups, stable)
    group_mask = torch.ones(grouped_scores.shape[:-1], dtype=torch.bool, device=scores.device)
    group_mask.scatter_(-1, top_k_groups_indices, False)
    masked_grouped_scores = grouped_scores.masked_fill(group_mask.unsqueeze(-1), float("-inf"))
    masked_scores = masked_grouped_scores.reshape(scores.shape)

    top_k_experts_indices = select_descending(masked_scores, n_activated_experts, stable)
    chosen_scores = torch.gather(scores, dim=-1, index=top_k_experts_indices)
    normalized_scores = chosen_scores / (chosen_scores.sum(dim=-1, keepdim=True) + epsilon)
    scaled_scores = normalized_scores * route_scale
    return top_k_experts_indices, scaled_scores


def hash_gate_golden_act(
    logits,
    input_ids,
    tid2eid,
    route_scale,
    epsilon,
    n_activated_experts,
    score_func="sqrtsoftplus",
):
    """PyTorch golden for the DeepSeek-V4 hash gate (matches ttnn ... moe_hash_gate).

    Expert selection is the static ``tid2eid[input_ids]`` lookup (not top-k); weights are the
    ``score_func`` activation of the logits gathered at those indices, normalized across the selected
    experts and scaled. Returns ``(indices, scaled_weights)`` shaped ``[*leading, n_activated_experts]``.
    """
    experts = logits.shape[-1]
    leading = logits.shape[:-1]
    flat_logits = logits.reshape(-1, experts)
    flat_ids = input_ids.reshape(-1).long()

    indices = tid2eid[flat_ids][:, :n_activated_experts].long()  # [tokens, n_activated]
    scores = score_activation(flat_logits, score_func)
    chosen = torch.gather(scores, dim=-1, index=indices)
    normalized = chosen / (chosen.sum(dim=-1, keepdim=True) + epsilon)
    scaled = normalized * route_scale
    return (
        indices.reshape(*leading, n_activated_experts),
        scaled.reshape(*leading, n_activated_experts),
    )


def calculate_average_recall(
    predicted_experts: torch.Tensor,
    reference_experts: torch.Tensor,
    predicted_weights: Optional[torch.Tensor] = None,
    reference_weights: Optional[torch.Tensor] = None,
    weight_rtol: float = 0.0,
) -> float:
    """Calculate average recall of predicted expert selections vs reference.

    Plain mode (no weights): fraction of reference experts also selected by the device.

    Tie-aware mode (per-expert gate weights supplied, aligned position-for-position with the
    index tensors, and weight_rtol > 0): a reference expert the device did NOT select is still
    counted as recovered if the device selected some other expert whose gate weight is within
    weight_rtol (relative) of the missed expert's weight. DeepSeek uses grouped top-k gating, so
    at a crowded selection boundary the device fp32 gate and the torch reference can pick different
    experts that carry near-equal weight — a numerically-ambiguous swap that leaves the routed
    output essentially unchanged (the block-level PCC stays ~0.999, and pcc_scores remains the
    correctness backstop for the selected-weight distribution).
    """
    recall = 0.0
    n = predicted_experts.shape[0]
    tie_aware = predicted_weights is not None and reference_weights is not None and weight_rtol > 0.0
    for i in range(n):
        pred_idx = [e.item() for e in predicted_experts[i]]
        ref_idx = [e.item() for e in reference_experts[i]]
        pred_set = set(pred_idx)
        ref_set = set(ref_idx)
        if not ref_set:
            continue
        hits = len(pred_set & ref_set)
        if tie_aware:
            # Gate weight of each selected expert, aligned by position with its index tensor.
            ref_w = {ref_idx[j]: reference_weights[i][j].item() for j in range(len(ref_idx))}
            pred_w = {pred_idx[j]: predicted_weights[i][j].item() for j in range(len(pred_idx))}
            extra_w = [pred_w[e] for e in (pred_set - ref_set)]  # device-only experts' weights
            for missed in ref_set - pred_set:
                wm = ref_w[missed]
                for k in range(len(extra_w)):  # credit one unconsumed device-only expert of tied weight
                    we = extra_w[k]
                    if we is not None and abs(we - wm) <= weight_rtol * max(abs(wm), abs(we), 1e-6):
                        hits += 1
                        extra_w[k] = None
                        break
        recall += hits / len(ref_set)
    return recall / n


def distinct_logits(shape, lo: float = -6.0, hi: float = 6.0, dtype=torch.float32) -> torch.Tensor:
    """Gate logits whose per-row values are distinct (so the monotonic score_func activation, and
    hence top-k / gather ordering, is unambiguous). Each row is a random subset of a shared set of
    distinct candidates in ``[lo, hi]``. Shared by the moe_grouped_topk and moe_hash_gate tests.
    """
    row_size = shape[-1]
    num_rows = int(torch.tensor(shape[:-1]).prod().item())
    candidates = torch.linspace(lo, hi, row_size * 4, dtype=dtype).unique()
    if candidates.numel() < row_size:
        raise ValueError(f"Cannot generate {row_size} distinct logits in [{lo}, {hi}].")
    rows = [candidates[torch.randperm(candidates.numel())[:row_size]] for _ in range(num_rows)]
    return torch.stack(rows).to(dtype).reshape(shape)


def build_padding_config(device, num_real: int):
    """ROW_MAJOR uint32 ``[[num_real, 0]]`` right-padding config shared by the moe gate ops.

    pad_side 0 == right padding: the leading ``num_real`` token rows are real, the rest are padding
    (routed to the sentinel expert id == total_experts).
    """
    import ttnn

    return ttnn.from_torch(
        torch.tensor([[num_real, 0]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )


def assert_gate_output(
    tt_indices: torch.Tensor,
    tt_weights: torch.Tensor,
    ref_indices: torch.Tensor,
    ref_weights: torch.Tensor,
    n_activated_experts: int,
    total_experts: int,
    num_real: int,
    apply_padding: bool,
    *,
    exact_recall: bool = False,
    recall_threshold: float = 0.9,
    pcc_threshold: float = 0.97,
) -> Tuple[float, float]:
    """Shared expert-selection (recall) + weight (PCC) check for the moe gate ops.

    Flattens both sides to ``[tokens, n_activated_experts]``, verifies that any padded rows route to
    the out-of-range sentinel expert (== ``total_experts``), then compares only the real rows.
    ``exact_recall`` requires recall == 1.0 (deterministic hash routing); otherwise recall must be
    >= ``recall_threshold``. Returns ``(recall, weights_pcc)``.
    """
    # Cast indices to long once so the uint16 device output can be compared without promotion errors.
    tt_indices = tt_indices.reshape(-1, n_activated_experts).long()
    ref_indices = ref_indices.reshape(-1, n_activated_experts).long()
    tt_weights = tt_weights.reshape(-1, n_activated_experts)
    ref_weights = ref_weights.reshape(-1, n_activated_experts)

    if apply_padding:
        pad_rows = tt_indices[num_real:]
        assert torch.all(
            pad_rows == total_experts
        ), f"Padded rows not all sentinel ({total_experts}); got {torch.unique(pad_rows).tolist()}"
        tt_indices, ref_indices = tt_indices[:num_real], ref_indices[:num_real]
        tt_weights, ref_weights = tt_weights[:num_real], ref_weights[:num_real]

    recall = calculate_average_recall(tt_indices, ref_indices)
    if exact_recall:
        assert recall == 1.0, f"Expected exact routing (recall 1.0), got {recall:.4f}"
    else:
        assert recall >= recall_threshold, f"Recall {recall:.4f} < {recall_threshold}"

    weights_passed, weights_pcc = comp_pcc(tt_weights.float(), ref_weights.float(), pcc=pcc_threshold)
    logger.info(
        f"[{'PASS' if weights_passed else 'FAIL'}] recall={recall:.4f} weights_pcc={weights_pcc:.4f} "
        f"(recall_thr={'1.0' if exact_recall else recall_threshold}, pcc_thr={pcc_threshold})"
    )
    assert weights_passed, f"Weights PCC {weights_pcc:.4f} < {pcc_threshold}"
    return recall, weights_pcc


def assert_index_domain(
    tt_indices: torch.Tensor,
    n_activated_experts: int,
    total_experts: int,
    num_real: int = 0,
    apply_padding: bool = False,
) -> None:
    """Reference-free invariants of a gate's expert-index output: every real token selects
    ``n_activated_experts`` distinct ids in range, every padded token carries the sentinel
    (== ``total_experts``)."""
    idx = tt_indices.reshape(-1, n_activated_experts).long()

    if apply_padding:
        pad_rows = idx[num_real:]
        assert torch.all(
            pad_rows == total_experts
        ), f"Padded rows must all be the sentinel {total_experts}; got {torch.unique(pad_rows).tolist()}"
        idx = idx[:num_real]

    out_of_range = ((idx < 0) | (idx >= total_experts)).any(dim=-1)
    assert not out_of_range.any(), (
        f"{int(out_of_range.sum())}/{out_of_range.numel()} tokens carry an expert id outside "
        f"[0, {total_experts}); first at token {int(out_of_range.nonzero()[0])} -> "
        f"{idx[out_of_range][0].tolist()}"
    )

    ordered = idx.sort(dim=-1).values
    duplicated = (ordered[:, 1:] == ordered[:, :-1]).any(dim=-1)
    assert not duplicated.any(), (
        f"{int(duplicated.sum())}/{duplicated.numel()} tokens select the same expert twice; "
        f"first at token {int(duplicated.nonzero()[0])} -> {idx[duplicated][0].tolist()}"
    )


def assert_indices_exact(tt_indices, ref_indices, n_activated_experts, context=""):
    """Element-wise index parity, no tolerance. Unlike ``assert_gate_output``'s set recall this sees
    order, which is the whole content of the stable-sort contract."""
    tt = tt_indices.reshape(-1, n_activated_experts).long()
    ref = ref_indices.reshape(-1, n_activated_experts).long()
    assert tt.shape == ref.shape, f"{context}shape {tuple(tt.shape)} != {tuple(ref.shape)}"

    mismatched = (tt != ref).any(dim=-1)
    if not mismatched.any():
        return
    first = int(mismatched.nonzero()[0])
    raise AssertionError(
        f"{context}{int(mismatched.sum())}/{mismatched.numel()} tokens differ; "
        f"first at token {first}: got {tt[first].tolist()} want {ref[first].tolist()}"
    )


@dataclass
class ValidationResult:
    """Result of tensor comparison."""

    passed: bool
    matches: int
    total: int
    mismatches: List[Tuple] = field(default_factory=list)
    name: str = "validation"
    # Set of (dispatch_group, chip) pairs that were actually validated
    validated_cells: set = field(default_factory=set)

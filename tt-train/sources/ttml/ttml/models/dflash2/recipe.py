"""Host side of TorchSpec's DFlash 2 training recipe: anchor sampling, loss weights and the learning-rate schedule.

Each function reproduces the TorchSpec code named in its docstring, so a step built from these trains on the same
anchors, weights and learning rate as TorchSpec's ``DFlashTrainer`` would.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


def anchor_candidates(loss_mask: np.ndarray, block_size: int) -> np.ndarray:
    """Positions usable as anchors (TorchSpec ``models/ops/anchors._candidates``): an anchor ``a`` needs ``a`` and
    ``a + 1`` both supervised, and ``a <= seq_len - block_size``. ``loss_mask`` is one sequence's ``[seq_len]``."""
    seq_len = loss_mask.shape[0]
    n = min(max(seq_len - block_size, 0) + 1, seq_len - 1)
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    valid = (loss_mask[:n] > 0.5) & (loss_mask[1 : n + 1] > 0.5)
    return np.nonzero(valid)[0].astype(np.int64)


def sample_anchor_positions(
    loss_mask: np.ndarray,
    num_anchors: int,
    block_size: int,
    rng: Optional[np.random.Generator] = None,
    offset_fraction: Optional[float] = None,
    max_gap: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """One sequence's anchors and keep mask, as TorchSpec ``sample_anchor_positions`` draws them.

    The supervised candidates are walked with stride ``clamp(count // num_anchors, 1, max_gap + 1)`` from a random
    phase, wrapping around, so every candidate is picked with probability ``num_anchors / count``. Slots past the
    candidate count are kept off (anchor 0, keep False). ``offset_fraction`` in ``[0, 1)`` replaces the random draw
    (TorchSpec's ``torch.rand``) so a test can match TorchSpec exactly.

    Returns ``anchors`` ``[num_anchors]`` int64 and ``keep`` ``[num_anchors]`` bool, in TorchSpec's slot order (not
    sorted: the walk wraps).
    """
    seq_len = loss_mask.shape[0]
    anchors = np.zeros(num_anchors, dtype=np.int64)
    keep = np.zeros(num_anchors, dtype=bool)
    if max(seq_len - block_size, 0) == 0:
        return anchors, keep
    if max_gap is None:
        max_gap = block_size
    cand = anchor_candidates(loss_mask, block_size)
    count = len(cand)
    if count == 0:
        return anchors, keep
    stride = min(max(count // num_anchors, 1), max_gap + 1)
    u = offset_fraction if offset_fraction is not None else (rng or np.random.default_rng()).random()
    offset = int(u * count)
    slot = np.arange(num_anchors)
    rank = (offset + slot * stride) % count
    keep = slot < count
    anchors = np.where(keep, cand[np.minimum(rank, count - 1)], 0)
    return anchors.astype(np.int64), keep


def sample_anchor_positions_uniform(
    loss_mask: np.ndarray, num_anchors: int, rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """One sequence's anchors as the DFlash paper (arXiv 2602.06036, App. A.1) draws them, in SpecForge's form
    (``select_anchors``): ``num_anchors`` distinct positions, uniformly at random, among those whose token and next
    token are both supervised (the response), sorted. A block may run past the sequence end; those rows get no loss
    (``loss_weights``). With fewer candidates the extra slots are anchor 0 with keep False, at the end.

    Returns ``anchors`` ``[num_anchors]`` int64 and ``keep`` ``[num_anchors]`` bool."""
    m = np.asarray(loss_mask) > 0.5
    cand = np.nonzero(m[:-1] & m[1:])[0].astype(np.int64)
    count = min(num_anchors, len(cand))
    rng = rng or np.random.default_rng()
    picked = np.sort(rng.choice(cand, size=count, replace=False)) if count else np.zeros(0, np.int64)
    anchors = np.zeros(num_anchors, dtype=np.int64)
    keep = np.zeros(num_anchors, dtype=bool)
    anchors[:count], keep[:count] = picked, True
    return anchors, keep


def loss_weights(
    anchors: np.ndarray, keep: np.ndarray, loss_mask: np.ndarray, block_size: int, decay_gamma: float
) -> np.ndarray:
    """Unnormalized loss weight of every block row ``[num_anchors * block_size]`` (TorchSpec ``DFlashModel.forward``'s
    ``objective_weights``): block kept, label inside the sequence, not the anchor row, label supervised, times
    ``exp(-(k - 1) / gamma)`` for row ``k`` of the block."""
    seq_len = loss_mask.shape[0]
    k = np.arange(block_size)
    labels = anchors[:, None] + k[None, :]
    inside = labels < seq_len
    supervised = np.where(inside, loss_mask[np.minimum(labels, seq_len - 1)], 0) > 0.5
    decay = np.exp(-np.maximum(k - 1, 0) / decay_gamma) if decay_gamma and decay_gamma > 0 else np.ones(block_size)
    w = keep[:, None] & inside & (k[None, :] > 0) & supervised
    return (w * decay[None, :]).reshape(-1).astype(np.float64)


def dpace_position_weights(confidences: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """TorchSpec ``_dpace_position_weights``: detached per-slot weights over draft positions ``1..B-1`` from draft
    confidences ``exp(-ce)`` ``[..., B - 1]``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"dpace_alpha must be in [0, 1], got {alpha}")
    c = np.asarray(confidences, dtype=np.float64)
    if c.shape[-1] == 0:
        return np.zeros_like(c, dtype=np.float64)
    smoothed = (1.0 - alpha) * c + alpha
    prefix = np.cumprod(smoothed, axis=-1)
    return np.cumsum(prefix[..., ::-1], axis=-1)[..., ::-1]


def dpace_row_weights(ce_per_row: np.ndarray, mask: np.ndarray, block_size: int, alpha: float = 0.5) -> np.ndarray:
    """TorchSpec ``loss_objective="dpace"`` row weights ``[..., num_anchors * block_size]`` from detached per-row token
    CE and binary eligibility ``mask`` (``loss_weights(..., decay_gamma=0)``)."""
    ce = np.asarray(ce_per_row, dtype=np.float64)
    m = (np.asarray(mask, dtype=np.float64) > 0.5).astype(np.float64)
    shape = ce.shape
    ce_b = ce.reshape(*shape[:-1], -1, block_size)
    dpace_w = np.ones_like(ce_b, dtype=np.float64)
    if block_size > 1:
        conf = np.exp(-np.clip(ce_b[..., 1:], 0.0, 80.0))
        dpace_w[..., 1:] = dpace_position_weights(conf, alpha)
    return (m.reshape(ce_b.shape) * dpace_w).reshape(shape)


def no_weight_decay_names(param_names) -> set:
    """Parameters excluded from decoupled weight decay when ``wd_2d_only`` is enabled: 1D RMSNorm scales, small conv
    base kernels, and sparse vocabulary-indexed selector codebooks."""
    skip_tokens = (
        "hidden_norm",
        "/norm",
        "layernorm",
        "prepare_base",
        "finish_base",
        "base_kernel",
        "predecessor_codebook",
        "successor_codebook",
    )
    return {k for k in param_names if any(tok in k for tok in skip_tokens)}


def device_row_weights(weights: np.ndarray, total_weight: float) -> np.ndarray:
    """Per-row weights for ``DFlash2Drafter.loss`` (which takes the mean of ``per_row * weight`` over a sequence's
    rows) so that summing every sequence's loss over the step gives TorchSpec's token-pooled objective
    ``sum(w * ce) / sum(w)`` (``DFlashTrainer._normalize_accumulated_gradients``): ``w * rows / total_weight``, with
    ``total_weight`` the summed weight of every sequence in the optimizer step (all replicas and micro-batches)."""
    if total_weight <= 0:
        return np.zeros_like(weights, dtype=np.float32)
    return (weights * weights.shape[-1] / total_weight).astype(np.float32)


def learning_rate(
    step: int, max_lr: float, total_steps: int, warmup_steps: int, min_lr: float = 0.0, init_lr: float = 0.0
) -> float:
    """TorchSpec ``LRSchedulerWithWarmup`` with ``decay_style="cosine"``: the learning rate for the update made at
    scheduler step ``step`` (0 for the first update; TorchSpec steps the scheduler after each update)."""
    if warmup_steps > 0 and step <= warmup_steps:
        return init_lr + (max_lr - init_lr) * step / warmup_steps
    if step > total_steps:
        return min_lr
    ratio = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    return min_lr + 0.5 * (math.cos(math.pi * ratio) + 1.0) * (max_lr - min_lr)


def acceptance_summary(seq_ids, accepted, block_size: int) -> dict:
    """Acceptance over a held-out set from each anchor's count of leading matches (0..``block_size`` - 1), given as one
    array per sequence in ``accepted`` (aligned with ``seq_ids``): ``tau`` = 1 + the mean over every anchor, ``reach``
    [j - 1] = the fraction of anchors with at least j matches (j = 1..``block_size`` - 1), and ``per_seq`` {seq_id:
    {"anchors", "matches"}} (anchor count and summed matches), which ``bootstrap_tau`` resamples."""
    counts = [np.asarray(a, dtype=np.int64) for a in accepted]
    allc = np.concatenate(counts) if counts else np.zeros(0, dtype=np.int64)
    n = len(allc)
    return {
        "tau": float(1 + allc.mean()) if n else float("nan"),
        "reach": [float((allc >= j).mean()) if n else float("nan") for j in range(1, block_size)],
        "per_seq": {str(int(s)): {"anchors": int(len(c)), "matches": int(c.sum())} for s, c in zip(seq_ids, counts)},
    }


def bootstrap_tau(per_seq: dict, base: Optional[dict] = None, samples: int = 2000, seed: int = 0) -> dict:
    """Bootstrap over sequences of an ``acceptance_summary`` ``per_seq`` table: tau = 1 + sum(matches) / sum(anchors)
    on each resample. With ``base`` (the same sequences evaluated with another drafter) it resamples the paired
    difference tau - tau_base instead. Returns {"value", "se", "lo", "hi"} (95% percentile interval)."""
    keys = sorted(per_seq, key=int)
    if base is not None:
        keys = [k for k in keys if k in base]
    a = np.array([per_seq[k]["anchors"] for k in keys], dtype=np.float64)
    m = np.array([per_seq[k]["matches"] for k in keys], dtype=np.float64)
    ab = np.array([base[k]["anchors"] for k in keys], dtype=np.float64) if base is not None else None
    mb = np.array([base[k]["matches"] for k in keys], dtype=np.float64) if base is not None else None

    def stat(i):
        v = m[i].sum() / a[i].sum()
        return v - mb[i].sum() / ab[i].sum() if base is not None else 1 + v

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(samples, len(keys)))
    boot = np.array([stat(i) for i in idx])
    return {
        "value": float(stat(np.arange(len(keys)))),
        "se": float(boot.std(ddof=1)),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
    }


def first_error_weights(
    top1: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    block_size: int,
    alpha: float,
    confidence: np.ndarray | None = None,
) -> np.ndarray:
    """Extra row weight ``[N, rows]`` for the first-error focal term: in each block (rows block-major, row 0 the anchor),
    the first supervised row ``k >= 1`` where the drafter's top-1 ``top1`` differs from ``labels`` gets ``alpha * c``,
    ``c`` the target's top-1 probability there (``confidence``; 1 when None). Blocks the drafter gets fully right add
    nothing."""
    n, rows = labels.shape
    nb = rows // block_size
    t = np.asarray(top1).reshape(n, nb, block_size)
    y = np.asarray(labels).reshape(n, nb, block_size)
    m = np.asarray(mask).reshape(n, nb, block_size) > 0.5
    miss = (t != y) & m
    miss[:, :, 0] = False
    has = miss.any(-1)
    first = miss.argmax(-1)
    c = np.ones((n, nb, block_size)) if confidence is None else np.asarray(confidence).reshape(n, nb, block_size)
    out = np.zeros((n, nb, block_size))
    ni, bi = np.nonzero(has)
    out[ni, bi, first[ni, bi]] = alpha * c[ni, bi, first[ni, bi]]
    return out.reshape(n, rows)


class AgreementStats:
    """How the drafter's top-1 relates to the target's top-32 at each draft slot, pooled over supervised rows with
    target labels (each slot on its own, not conditioned on earlier slots matching):

    * ``top1_eq_target_argmax``, ``top1_eq_sampled``: the drafter's top-1 is the target's argmax / the sampled token;
    * ``sampled_eq_target_argmax``: the target's own sample is its argmax (what sampling leaves to match);
    * ``target_p_of_top1``: the target's probability of the drafter's top-1 (0 outside its top-32), the chance a
      temperature-1 target sample accepts it; ``target_p_top1``: the target's top-1 probability, its ceiling;
    * on rows whose top-1 is not the target's argmax: ``miss_target_p_top1`` (the target's confidence there),
      ``miss_target_uncertain`` (share with target top-1 probability < 0.5) and ``miss_argmax_rank`` (share with the
      target's argmax at the drafter's rank 2, 3-4, 5-K, or outside its top-K candidates)."""

    BINS = ("2", "3-4", "5-K", "outside")

    def __init__(self, slots: int, k: int):
        self.k = k
        z = lambda: np.zeros(slots)
        self.n, self.eq_arg, self.eq_samp, self.samp_arg, self.p_d, self.p1 = z(), z(), z(), z(), z(), z()
        self.miss, self.miss_p1, self.miss_unc = z(), z(), z()
        self.rank = np.zeros((slots, len(self.BINS)))

    def add(self, cand, sampled, target_argmax, t_ids, t_p, mask):
        """``cand`` [n, slots, K] drafter candidates (top-1 first), ``sampled``/``target_argmax`` [n, slots],
        ``t_ids``/``t_p`` [n, slots, 32] the target's top-32, ``mask`` [n, slots] rows to count."""
        m = mask.astype(np.float64)
        d = cand[:, :, 0]
        p = t_p / np.maximum(t_p.sum(-1, keepdims=True), 1e-9)
        eq = d == target_argmax
        self.n += m.sum(0)
        self.eq_arg += (eq * m).sum(0)
        self.eq_samp += ((d == sampled) * m).sum(0)
        self.samp_arg += ((sampled == target_argmax) * m).sum(0)
        self.p_d += (((t_ids == d[..., None]) * p).sum(-1) * m).sum(0)
        self.p1 += (p[..., 0] * m).sum(0)
        w = m * ~eq
        self.miss += w.sum(0)
        self.miss_p1 += (p[..., 0] * w).sum(0)
        self.miss_unc += ((p[..., 0] < 0.5) * w).sum(0)
        hit = cand == target_argmax[..., None]
        r = np.where(hit.any(-1), hit.argmax(-1), self.k)  # 0-based rank, K when outside
        for b, (lo, hi) in enumerate(((1, 2), (2, 4), (4, self.k), (self.k, self.k + 1))):
            self.rank[:, b] += (((r >= lo) & (r < hi)) * w).sum(0)

    def summary(self) -> dict:
        n, miss = np.maximum(self.n, 1), np.maximum(self.miss, 1)

        def both(num, den):
            return {"per_slot": [round(float(x), 4) for x in num / den], "all": round(float(num.sum() / den.sum()), 4)}

        return {
            "rows": int(self.n.sum()),
            "top1_eq_target_argmax": both(self.eq_arg, n),
            "top1_eq_sampled": both(self.eq_samp, n),
            "sampled_eq_target_argmax": both(self.samp_arg, n),
            "target_p_of_top1": both(self.p_d, n),
            "target_p_top1": both(self.p1, n),
            "miss_rows": int(self.miss.sum()),
            "miss_target_p_top1": both(self.miss_p1, miss),
            "miss_target_uncertain": both(self.miss_unc, miss),
            "miss_argmax_rank": {b: both(self.rank[:, i], miss) for i, b in enumerate(self.BINS)},
        }


class TopKDistStats:
    """Shape of the target's and the drafter's next-token distributions at each draft slot, pooled over supervised
    rows with target labels: mean probability at ranks 1..``k`` for each (the target's from its top-32, the
    drafter's normalized over the full vocabulary), ``overlap`` (share of the target's top-``k`` ids in the drafter's
    top-``k``) and ``target_mass_in_drafter_topk`` (target probability, over its top-32, on the drafter's top-``k``)."""

    def __init__(self, slots: int, k: int = 16):
        self.k = k
        self.n = np.zeros(slots)
        self.t, self.d = np.zeros((slots, k)), np.zeros((slots, k))
        self.overlap, self.mass = np.zeros(slots), np.zeros(slots)

    def add(self, d_ids, d_p, t_ids, t_p, mask):
        """``d_ids``/``d_p`` [n, slots, >=k] the drafter's top candidates (descending) and their probabilities,
        ``t_ids``/``t_p`` [n, slots, 32] the target's top-32 (ids -1 where padded), ``mask`` [n, slots]."""
        k, m = self.k, mask.astype(np.float64)
        o = np.argsort(-t_p, -1, kind="stable")
        t_ids, t_p = np.take_along_axis(t_ids, o, -1), np.take_along_axis(t_p, o, -1).astype(np.float64)
        d_ids, d_p = d_ids[..., :k], d_p[..., :k].astype(np.float64)
        self.n += m.sum(0)
        self.t += (t_p[..., :k] * m[..., None]).sum(0)
        self.d += (d_p * m[..., None]).sum(0)
        in_d = (t_ids[..., :, None] == d_ids[..., None, :]).any(-1) & (t_ids >= 0)  # [n, slots, 32]
        self.overlap += (in_d[..., :k].sum(-1) / k * m).sum(0)
        self.mass += ((t_p * in_d).sum(-1) * m).sum(0)

    def summary(self) -> dict:
        n = np.maximum(self.n, 1)[:, None]
        r = lambda a: [[round(float(x), 5) for x in row] for row in a]
        return {
            "rows": int(self.n.sum()),
            "k": self.k,
            "target_p_by_rank": r(self.t / n),
            "drafter_p_by_rank": r(self.d / n),
            "overlap": [round(float(x), 4) for x in self.overlap / n[:, 0]],
            "target_mass_in_drafter_topk": [round(float(x), 4) for x in self.mass / n[:, 0]],
        }

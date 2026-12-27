# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Optional compact reference for repeated all-position Galaxy replays."""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..reference.cache import cached_reference, update_tensor
from .compare_replays import compare_top1, reference_top1


class ReferenceTop1:
    """Reuse CPU head decisions. Never cache a device prediction or a pass/fail result."""

    def __init__(self, folder, ref):
        self.ref = ref
        weight = ref.head_weights()[2]
        self.vocab = len(weight)
        self.folder = Path(folder)
        # Changes to FP32 head math, input precision or actual head values require a fresh projection.
        root = Path(__file__).resolve().parents[1]
        self.base = hashlib.sha256(b"top1-v2")
        self.base.update((root / "reference/model.py").read_bytes())
        self.base.update((root / "scripts/compare_replays.py").read_bytes())
        update_tensor(self.base, weight)

    def labels(self, hidden):
        ids, gap = cached_reference(
            self.folder, self.base, [hidden], ("ids", "gap"), lambda: reference_top1(self.ref.logits(hidden))
        )
        if (
            ids.dtype != torch.int64
            or gap.dtype != torch.float32
            or ids.shape != (len(hidden),)
            or gap.shape != ids.shape
            or (ids < 0).any()
            or (ids >= self.vocab).any()
            or not torch.isfinite(gap).all()
            or (gap < 0).any()
        ):
            raise ValueError("Invalid cached reference labels")
        return ids, gap


def prediction_tiles(rows):
    """Validation head order. Each tile collects 32 consecutive rows from each SP shard."""
    if rows != 2560:
        raise ValueError("Prediction capture requires a complete 2,560-token chunk")
    return torch.arange(rows).view(4, -1).split(32, dim=1)


def score_projections(ref, expected, start, projections, *, labels=None, capture=None):
    """Check a complete chunk in arbitrary SP order, one vocabulary projection at a time."""
    rows = len(expected)
    positions_seen = torch.zeros(rows, dtype=torch.bool)
    capture_vocab = None
    if capture is not None:
        # Scoring sees strided SP tiles. Persist decisions in prompt order, never the vocabulary logits.
        decisions = {
            "pred": torch.empty(rows, dtype=torch.long),
            "ids": torch.empty(rows, dtype=torch.long),
            "margins": torch.empty(rows, dtype=torch.float32),
        }
    matches = eligible = hits = 0
    largest_flip = None
    for positions, logits in projections:
        if (
            positions.ndim != 1
            or positions.dtype != torch.long
            or not len(positions)
            or positions.min() < 0
            or positions.max() >= rows
            or positions.unique().numel() != len(positions)
            or positions_seen[positions].any()
        ):
            raise ValueError("Invalid or repeated prediction positions")
        if len(logits) != len(positions):
            raise ValueError("Incomplete vocabulary projection")
        positions_seen[positions] = True
        inputs = expected[positions]
        if labels is None:
            target = ref.logits(inputs)
            ids, gap = reference_top1(target)
            vocab = target.shape[-1]
            del target
        else:
            if labels.ref is not ref:
                raise ValueError("Reference labels belong to another model")
            ids, gap = labels.labels(inputs)
            vocab = labels.vocab
        same, gap, selected = compare_top1(logits, ids, gap, vocab)
        if capture is not None:
            if capture_vocab is not None and capture_vocab != vocab:
                raise ValueError("Changing vocabulary during prediction capture")
            capture_vocab = vocab
            decisions["pred"][positions] = logits.argmax(dim=-1)
            decisions["ids"][positions] = ids
            decisions["margins"][positions] = gap
        matches += int(same.sum())
        eligible += int(selected.sum())
        hits += int((same & selected).sum())
        if not same.all():
            worst = gap[~same].max()
            position = start + int(positions[(~same) & (gap == worst)].min())
            if largest_flip is None or (float(worst), -position) > (largest_flip["gap"], -largest_flip["position"]):
                largest_flip = dict(position=position, gap=float(worst))
    if not rows or not positions_seen.all():
        raise ValueError("Missing prediction positions")
    if capture is not None:
        save_file(decisions, capture, metadata={"start": str(start), "vocab": str(capture_vocab)})
    return dict(rows=rows, top1_matches=matches, eligible=eligible, matched=hits, largest_flip=largest_flip)

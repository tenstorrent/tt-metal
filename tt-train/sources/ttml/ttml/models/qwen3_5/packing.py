# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Sequence packing for Qwen3.5 SFT: several (prompt, answer) examples per sequence, isolated from each other.

Isolation needs three things, because Qwen3.5 mixes tokens in three ways:
  * full attention  -> a block-diagonal causal mask (a token sees only its own example);
  * Gated DeltaNet recurrent state -> reset at every example start (after the first) by adding a large negative
    value to the decay gate g there (exp(g) ~ 0 kills the carried state; ``chunk_gated_delta_rule`` only uses g through exp of
    cumulative-gate differences and exp(gc) factors on the incoming state, so this is an exact reset);
  * the 4-tap causal conv -> ``GAP`` (= 3) filler tokens between examples whose conv input is zeroed in every
    DeltaNet layer (``conv_keep``), so each example's conv window starts from zeros, as at a sequence start.

With all three, a packed example's loss and gradients equal those of the example run alone
(tests/python/test_qwen3_5_packing.py::test_packed_loss_and_gradients_match_separate_runs).

    packs = pack(examples, seq=1024)                      # examples: [(prompt_ids, answer_ids), ...]
    collate = partial(packed_collate, eos_id=eos, seq=1024, mapper=mapper)
    trainer = SFTTrainer(model=model, train_dataloader=InMemoryDataloader(packs, collate, batch), ...)

``packed_collate`` returns a ``ttml.datasets.Batch`` carrying its own ``attention_mask`` and, in ``model_kwargs``,
the DeltaNet isolation tensors, which ``SFTTrainer`` passes to ``Qwen3_5.forward``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

import ttml
import ttnn
from ttml.datasets import Batch

GAP = 3  # = conv kernel - 1
RESET = -30.0  # added to g at a segment start: exp(-30) ~ 1e-13


def pack(
    examples: Sequence[tuple[list[int], list[int]]], seq: int, seed: int = 0
) -> list[list[tuple[list[int], list[int]]]]:
    """Greedy packing in a shuffled order. Each example costs len(prompt) + len(answer) + 1 (EOS) + GAP tokens."""
    order = np.random.default_rng(seed).permutation(len(examples))
    packs, cur, used = [], [], 0
    for i in order:
        p, a = examples[i]
        cost = len(p) + len(a) + 1 + GAP
        if cost > seq:  # too long to pack: truncate the prompt, as the unpacked collate does
            budget = seq - len(a) - 1 - GAP
            if budget < 1:
                raise ValueError(f"answer of {len(a)} tokens leaves no room for a prompt in seq={seq}")
            p = p[-budget:]
            cost = len(p) + len(a) + 1 + GAP
        if cur and used + cost > seq:
            packs.append(cur)
            cur, used = [], 0
        cur.append((list(p), list(a)))
        used += cost
    if cur:
        packs.append(cur)
    return packs


def packed_arrays(packs, *, eos_id: int, seq: int):
    """Numpy arrays for a batch of packs (shared by the collate and the tests).

    Returns ids [B, T], labels [B, T], loss weight [B, T] (label space), attention mask [B, 1, T, T],
    DeltaNet reset [B, 1, T, 1] (RESET at each example's first token after the first example, else 0),
    conv keep [B, 1, T, 1] (0 at filler tokens: gaps and trailing padding) and the answer label spans.
    """
    b = len(packs)
    ids = np.full((b, seq), eos_id, dtype=np.uint32)
    weight = np.zeros((b, seq), dtype=np.float32)  # label space: position t predicts token t + 1
    seg = np.zeros((b, seq), dtype=np.int32)
    keep = np.zeros((b, seq), dtype=np.float32)
    reset = np.zeros((b, seq), dtype=np.float32)
    spans = []  # per pack: list of (start, end) answer label positions, for tests
    for r, examples in enumerate(packs):
        pos, s, row_spans = 0, 0, []
        for p, a in examples:
            a = a + [eos_id]
            n = len(p) + len(a)
            ids[r, pos : pos + len(p)] = p
            ids[r, pos + len(p) : pos + n] = a
            seg[r, pos : pos + n] = s
            keep[r, pos : pos + n] = 1.0
            if pos:
                # One offset per example: the gap before it feeds zeros to the conv, so it adds nothing to the state
                # but decay; a second offset would only cost precision in the chunk's cumulative gate.
                reset[r, pos] = RESET
            # The last prompt token predicts the first answer token; with no prompt the first answer token has no
            # predictor in its own segment, so the loss starts at it (as when the example runs alone).
            lo, hi = (pos + len(p) - 1 if p else pos), pos + n - 1
            weight[r, lo:hi] = 1.0
            row_spans.append((lo, hi))
            pos += n
            seg[r, pos : pos + GAP] = s + 1  # filler gap: its own attention segment
            pos += GAP
            s += 2
        seg[r, pos:] = s  # trailing padding: its own attention segment
        spans.append(row_spans)
    labels = np.full_like(ids, eos_id)
    labels[:, :-1] = ids[:, 1:]
    causal = np.tril(np.ones((seq, seq), dtype=bool))
    mask = (seg[:, :, None] == seg[:, None, :]) & causal[None]
    return ids, labels, weight, mask.astype(np.float32)[:, None], reset[:, None, :, None], keep[:, None, :, None], spans


def packed_collate(packs, *, eos_id: int, seq: int, mapper) -> Batch:
    ids, labels, weight, mask, reset, keep, _ = packed_arrays(packs, eos_id=eos_id, seq=seq)
    b = len(packs)
    total = weight.sum()
    if total > 0:
        weight *= (b * seq) / total
    f = ttml.autograd.Tensor.from_numpy
    return Batch(
        input_ids=f(ids.reshape(b, 1, 1, seq), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper),
        labels=f(labels, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper),
        loss_mask=f(weight.reshape(b, 1, seq, 1), ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper),
        attention_mask=f(mask, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper),
        model_kwargs={
            "deltanet_reset": f(reset, ttnn.Layout.TILE, ttnn.DataType.FLOAT32, mapper),
            "conv_keep": f(keep, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper),
        },
    )

# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Concrete TTMLDataloader and SFT collate function for HuggingFace datasets."""

from typing import Any, Callable, Iterator, Optional

import ml_dtypes
import numpy as np
import ttnn

import ttml
from ttml.datasets.dataloader import Batch, TTMLDataloader


class InMemoryDataloader(TTMLDataloader):
    """Concrete :class:`TTMLDataloader` for in-memory and HuggingFace datasets.

    Iterates the dataset by index, groups examples into batches, and calls the
    injected ``collate_fn`` to produce :class:`Batch` objects with ttml tensors.

    Each pass is one epoch. When ``shuffle=True`` the order is a pure function of ``(seed, epoch)``
    via a local generator. The caller (e.g. ``SFTTrainer``)
    is responsible for re-iterating when another epoch is needed.

    Example::

        from functools import partial
        from datasets import load_dataset
        from ttml.datasets import InMemoryDataloader, sft_collate_fn

        dataset = load_dataset("trl-lib/Capybara", split="train")
        collate = partial(sft_collate_fn, max_seq_len=2048, pad_token_id=tokenizer.pad_token_id)
        loader = InMemoryDataloader(dataset, collate, batch_size=8, shuffle=True, seed=42)
    """

    def __init__(
        self,
        dataset: Any,
        collate_fn: Callable,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__(dataset, collate_fn, batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0
        self._position = 0  # batches yielded so far in the current epoch (the mid-epoch resume offset)

    def _epoch_indices(self, epoch: int) -> np.ndarray:
        """Index order for ``epoch`` — a pure function of ``(seed, epoch)``, off a local generator."""
        n = len(self.dataset)
        if not self.shuffle:
            return np.arange(n)
        return np.random.default_rng([self.seed, epoch]).permutation(n)

    def __iter__(self) -> Iterator[Batch]:
        n = len(self.dataset)
        indices = self._epoch_indices(self._epoch)
        end = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for i in range(self._position * self.batch_size, end, self.batch_size):  # resume offset
            batch_indices = indices[i : i + self.batch_size]
            if self.drop_last and len(batch_indices) < self.batch_size:
                break
            examples = [self.dataset[int(j)] for j in batch_indices]
            self._position += 1
            yield self.collate_fn(examples)
        # Reached only on full exhaustion: advance to the next epoch's order, reset the offset.
        self._epoch += 1
        self._position = 0

    @property
    def epoch(self) -> int:
        """The 0-based epoch of the last batch it yielded. It moves on only when an iteration runs out, so the last
        batch of an epoch still counts as that epoch's; ``get_state_dict`` saves it with the position."""
        return self._epoch

    def get_state_dict(self) -> dict:
        return {"seed": self.seed, "epoch": self._epoch, "position": self._position}

    def set_state_dict(self, state: dict) -> None:
        self.seed = state["seed"]
        self._epoch = state["epoch"]
        self._position = state["position"]

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size


def sft_collate_fn(
    examples: list,
    max_seq_len: int,
    pad_token_id: int,
    *,
    mapper: Optional[Any] = None,
    batch_size: Optional[int] = None,
    pad_to_max_seq_len: bool = False,
) -> Batch:
    """Collate a list of SFT examples into a :class:`Batch` with ttml tensors.

    Each example must be a dict with:

    * ``"input_ids"`` — list of token IDs for the full sequence
      (prompt + completion concatenated).
    * ``"labels"`` — list of token IDs the same length as ``input_ids``,
      set to ``-100`` (loss is not computed there) at the positions whose target is a
      prompt token, i.e. ``t < prompt_len - 1``.
      ``labels[t]`` is scored against the logits at position ``t`` and is not
      shifted here, so it must already be the next-token target of ``input_ids[t]``.

    The function:

    1. Pads sequences to the longest in the batch (capped at ``max_seq_len``).
    2. Converts ``labels == -100`` positions to ``pad_token_id`` so ttml's
       uint32 label tensors stay valid, and records which positions are masked.
    3. Normalises ``loss_mask`` so that ``mean(loss * loss_mask)`` equals the
       per-completion-token loss regardless of batch composition.

    ``mapper`` (a ``ttnn`` mesh mapper) distributes the three tensors over the mesh, sharding the
    batch dim across the data-parallel devices as ``causal_lm_collate_fn`` does. ``batch_size``
    pads a short batch (the last one of a dataloader that keeps every example) with fully masked
    rows up to that size, so the batch still splits evenly over the data-parallel devices and
    its loss is the mean over its real tokens alone. ``pad_to_max_seq_len`` pads every batch to
    ``max_seq_len`` instead of its longest example's length: device attention needs a whole number
    of 32-token tiles, and one shape for every batch compiles its programs once. The three are
    keyword-only.

    Returns a :class:`Batch` with ttml tensors in the standard shapes:

    * ``input_ids``  — ``[B, 1, 1, T]`` uint32
    * ``labels``     — ``[B, T]``        uint32
    * ``loss_mask``  — ``[B, 1, T, 1]`` bfloat16
    """
    from ttml.common.utils import validate_positive_int

    if not examples:
        raise ValueError("sft_collate_fn: examples must be non-empty")
    max_seq_len = validate_positive_int(max_seq_len, what="sft_collate_fn: max_seq_len")
    if not isinstance(pad_to_max_seq_len, bool):
        raise TypeError(f"sft_collate_fn: pad_to_max_seq_len must be bool, got {type(pad_to_max_seq_len).__name__}")
    if batch_size is not None:
        batch_size = validate_positive_int(batch_size, what="sft_collate_fn: batch_size")
        if len(examples) > batch_size:
            raise ValueError(f"sft_collate_fn: {len(examples)} examples for a batch of {batch_size}")
    else:
        batch_size = len(examples)
    for i, ex in enumerate(examples):
        if len(ex["labels"]) != len(ex["input_ids"]):
            raise ValueError(
                f"sft_collate_fn: example {i} has {len(ex['input_ids'])} input_ids and {len(ex['labels'])} labels"
            )
    longest = max(len(e["input_ids"]) for e in examples)
    if longest == 0:
        raise ValueError("sft_collate_fn: examples must contain at least one token")
    seq_len = max_seq_len if pad_to_max_seq_len else min(longest, max_seq_len)

    input_ids_np = np.full((batch_size, seq_len), pad_token_id, dtype=np.uint32)
    labels_np = np.full((batch_size, seq_len), pad_token_id, dtype=np.uint32)
    loss_mask_np = np.zeros((batch_size, 1, seq_len, 1), dtype=np.float32)

    for i, ex in enumerate(examples):
        ids = list(ex["input_ids"])[:seq_len]
        lbs = list(ex["labels"])[:seq_len]
        n = len(ids)
        input_ids_np[i, :n] = ids
        for t, lb in enumerate(lbs):
            if lb != -100:
                labels_np[i, t] = lb
                loss_mask_np[i, 0, t, 0] = 1.0
            else:
                labels_np[i, t] = pad_token_id

    # Normalise: scale so mean(loss * loss_mask) = per-completion-token loss.
    total = loss_mask_np.sum()
    if total > 0:
        loss_mask_np *= (batch_size * seq_len) / total

    return Batch(
        input_ids=ttml.autograd.Tensor.from_numpy(
            input_ids_np.reshape(batch_size, 1, 1, seq_len), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper
        ),
        labels=ttml.autograd.Tensor.from_numpy(labels_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32, mapper),
        loss_mask=ttml.autograd.Tensor.from_numpy(loss_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper),
    )


def _causal_lm_arrays(examples: list, seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch_size = len(examples)

    input_ids_np = np.zeros((batch_size, 1, 1, seq_len), dtype=np.uint32)
    labels_np = np.zeros((batch_size, seq_len), dtype=np.uint32)
    loss_mask_np = np.ones((batch_size, 1, seq_len, 1), dtype=np.float32)

    for i, ex in enumerate(examples):
        ids = ex["input_ids"][:seq_len]
        lbs = ex["labels"][:seq_len]
        n = len(ids)
        input_ids_np[i, 0, 0, :n] = ids
        labels_np[i, :n] = lbs
        if n < seq_len:
            loss_mask_np[i, 0, n:, 0] = 0.0

    total = loss_mask_np.sum()
    if total > 0:
        loss_mask_np *= (batch_size * seq_len) / total

    return input_ids_np, labels_np, loss_mask_np


def causal_lm_collate_fn(
    examples: list,
    seq_len: int,
    mapper: Optional[Any] = None,
) -> Batch:
    """Collate causal-LM examples — every position contributes to the loss.

    Each example is a dict with ``"input_ids"`` and ``"labels"`` (already
    shifted by one for next-token prediction).  Shorter sequences are
    zero-padded and the padded tail is masked out.  The ``loss_mask`` is
    renormalised so ``mean(loss * loss_mask)`` equals the per-completion-token
    loss regardless of batch composition (see :class:`Batch` docstring).

    When ``mapper`` is given (typically ``mesh.axis_mapper("dp", tdim=0)``)
    all three tensors are sharded across the dp axis.
    """
    input_ids_np, labels_np, loss_mask_np = _causal_lm_arrays(examples, seq_len)
    return Batch(
        input_ids=ttml.autograd.Tensor.from_numpy(
            input_ids_np,
            ttnn.Layout.ROW_MAJOR,
            ttnn.DataType.UINT32,
            mapper,
        ),
        labels=ttml.autograd.Tensor.from_numpy(
            labels_np,
            ttnn.Layout.ROW_MAJOR,
            ttnn.DataType.UINT32,
            mapper,
        ),
        loss_mask=ttml.autograd.Tensor.from_numpy(
            loss_mask_np.astype(ml_dtypes.bfloat16),
            ttnn.Layout.TILE,
            ttnn.DataType.BFLOAT16,
            mapper,
        ),
    )


def causal_lm_cp_collate_fn(examples: list, seq_len: int) -> Batch:
    """``causal_lm_collate_fn`` for context parallelism: the tensors take the parallelism context's batch layout
    (``ttml.core.distributed.shard_sequence``)."""
    input_ids_np, labels_np, loss_mask_np = _causal_lm_arrays(examples, seq_len)
    shard = ttml.core.distributed.shard_sequence
    return Batch(
        input_ids=shard(input_ids_np, 3, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        labels=shard(labels_np, 1, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        loss_mask=shard(loss_mask_np, 2, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
    )

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared device-free stubs and tiny-Llama / causal-LM builders for SFTTrainer tests."""

from __future__ import annotations

from functools import partial

import numpy as np

import ttml
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import AbstractModuleBase, LoraConfig, LoraModel
from ttml.parallel import TPStrategy

VOCAB = 64
SEQ = 32


class FakeTensor:
    """Minimal stand-in for ``ttml.autograd.Tensor`` used in device-free dataloader and trainer tests."""

    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    @staticmethod
    def from_numpy(arr, layout, dtype, mapper=None):
        return FakeTensor(arr)

    def to_numpy(self, dtype=None, composer=None):
        return self._arr

    def __mul__(self, other):
        v = other._arr if isinstance(other, FakeTensor) else other
        return FakeTensor(self._arr * v)

    __rmul__ = __mul__

    def backward(self, retain_graph):
        pass


class NoParamsModel(AbstractModuleBase):
    """Zero-parameter module for device-free ``SFTTrainer`` control-flow tests."""

    def __init__(self, output=None) -> None:
        super().__init__()
        self._output = output

    def forward(self, input_ids, attention_mask):
        return self._output


class MockOptimizer(ttml.optimizers.OptimizerBase):
    """Single param-group stub optimizer recording the LR applied at each ``step()``."""

    def __init__(self, lr: float = 1e-3) -> None:
        super().__init__(ttml.NamedParameters())
        self.lr = lr
        self.stepped_lrs: list[float] = []

    def zero_grad(self):
        pass

    def step(self):
        self.stepped_lrs.append(self.lr)

    def get_group_lrs(self):
        return [self.lr]

    def set_group_lrs(self, lrs):
        (self.lr,) = lrs


def causal_lm_dataset(n: int = 24, *, seq_len: int = SEQ, vocab_size: int = VOCAB, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, (n, seq_len + 1))
    return [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]


def causal_lm_loader(
    n: int = 24,
    *,
    batch_size: int = 2,
    seq_len: int = SEQ,
    vocab_size: int = VOCAB,
    shuffle: bool = False,
    seed: int = 0,
    loader_seed: int = 0,
) -> InMemoryDataloader:
    return InMemoryDataloader(
        causal_lm_dataset(n, seq_len=seq_len, vocab_size=vocab_size, seed=seed),
        partial(causal_lm_collate_fn, seq_len=seq_len),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=loader_seed,
    )


def tiny_llama(
    seed: int = 0,
    *,
    num_hidden_layers: int = 2,
    num_key_value_heads: int = 2,
    lora: bool = False,
    lora_seed: int | None = None,
    tp_strategy: TPStrategy = TPStrategy.NONE,
    dropout: float = 0.0,
    vocab_size: int = VOCAB,
    seq_len: int = SEQ,
):
    ttml.manual_seed(seed)
    np.random.seed(seed if lora_seed is None else lora_seed)  # LoRA's A is drawn from numpy's global generator
    model = Llama(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=num_key_value_heads,
            num_hidden_layers=num_hidden_layers,
            intermediate_size=64,
            vocab_size=vocab_size,
            max_position_embeddings=seq_len,
            attention_dropout=dropout,
            mlp_dropout=dropout,
            tp_strategy=tp_strategy,
        )
    )
    if lora:
        model = LoraModel(model, LoraConfig(rank=4, alpha=8, target_modules=["qkv_linear", "w2"]))
    return model


def canonical_param_bytes(model) -> dict[str, bytes]:
    """Every parameter's canonical host bytes, for bit-for-bit parity checks across runs."""
    import ttml.distributed_checkpointing as dcp

    return {name: array.tobytes() for name, array in dcp.canonical_parameters(model)}

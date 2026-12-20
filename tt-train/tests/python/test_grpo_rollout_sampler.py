# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from ttml.trainers.grpo_trainer import ttml_rollout_sampler as rollout


class _HostTensor:
    def __init__(self, value, *_):
        self.value = value

    @classmethod
    def from_numpy(cls, value, *_):
        return cls(torch.from_numpy(value))

    def get_value(self):
        return self.value

    def shape(self):
        return self.value.shape


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __len__(self):
        return 32

    def convert_tokens_to_ids(self, token):
        return None


def test_qwen3_rollout_masks_rows_past_tokenizer(monkeypatch):
    tokenizer = _Tokenizer()

    class Model:
        config = SimpleNamespace(num_hidden_layers=1, max_position_embeddings=64)

        def __call__(self, inputs, mask, **kwargs):
            batch, _, _, sequence = inputs.shape()
            logits = torch.full((batch, 1, sequence, 64), -2.0)
            logits[..., 4 if sequence > 1 else 5] = -1.0
            logits[..., len(tokenizer)] = 0.0
            return _HostTensor(logits)

    def sample_op(logits, temperature, seed, mask, seed_axes):
        values = logits.get_value()
        if mask is not None:
            values = values - mask.get_value()
        return _HostTensor(values.argmax(dim=-1, keepdim=True))

    def slice_tensor(value, starts, ends):
        return value[tuple(slice(start, end) for start, end in zip(starts, ends))]

    monkeypatch.setattr(rollout, "Qwen3", Model)
    cache = SimpleNamespace(get_seq_length=lambda: 32, clear=lambda: None)
    monkeypatch.setattr(rollout, "Qwen3KVCache", lambda *_: cache)
    monkeypatch.setattr(rollout, "run_mode", lambda *_: nullcontext())
    monkeypatch.setattr(rollout, "no_grad", nullcontext)
    monkeypatch.setattr(rollout.ttml.autograd, "AutoContext", SimpleNamespace(get_instance=Mock()))
    monkeypatch.setattr(rollout.ttml.autograd, "Tensor", _HostTensor)
    monkeypatch.setattr(rollout.ttml.ops.sample, "sample_op", sample_op)
    monkeypatch.setattr(
        rollout.ttml.ops.reshape, "reshape", lambda tensor, shape: _HostTensor(tensor.get_value().reshape(shape))
    )
    monkeypatch.setattr(
        rollout.ttml.ops.loss, "cross_entropy_loss", lambda logits, tokens, _: _HostTensor(torch.zeros(tokens.shape()))
    )
    monkeypatch.setattr(rollout.ttnn, "deallocate", lambda value, **_: None)
    monkeypatch.setattr(rollout.ttnn, "to_torch", lambda tensor, **_: tensor)
    monkeypatch.setattr(rollout.ttnn, "slice", slice_tensor)
    monkeypatch.setattr(rollout.ttnn, "clone", torch.clone)

    layout = SimpleNamespace(num_shards=1, seed_axes=None, composer=None, mapper=None)
    sampler = rollout.TTMLRolloutSampler(Model(), tokenizer, 2, 0.0, 1, batch_layout=layout)

    # The first padded row wins both steps unless the sampler applies the vocabulary mask.
    assert sampler.generate([[2, 3]]).completions == [[4, 5]]

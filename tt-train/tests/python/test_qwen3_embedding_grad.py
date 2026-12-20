# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from ttml.models import qwen3


class GraphTensor:
    def __init__(self, shape, parent=None):
        self.value = tuple(shape)
        self.parent = parent
        self.grad_initialized = False

    def shape(self):
        return self.value

    def get_value(self):
        return self.value

    def backward(self):
        self.grad_initialized = True
        if self.parent is not None:
            self.parent.backward()


@pytest.mark.parametrize("seq_len", [32, 33])
def test_qwen3_embedding_grad(monkeypatch, seq_len):
    weight = GraphTensor((1, 1, 128, 64))

    def embed(tokens):
        assert tokens.shape() == (1, 1, 1, ((seq_len + 31) // 32) * 32)
        return GraphTensor((1, 1, tokens.shape()[-1], 64), parent=weight)

    def pad_value(shape, padding, value):
        return tuple(extent + before + after for extent, (before, after) in zip(shape, padding, strict=True))

    def slice_value(shape, start, end, step):
        return tuple(
            len(range(*slice(lo, hi, stride).indices(extent)))
            for extent, lo, hi, stride in zip(shape, start, end, step, strict=True)
        )

    def slice_with_grad(tensor, dim, start, end):
        shape = list(tensor.shape())
        shape[dim] = end - start
        return GraphTensor(shape, parent=tensor)

    monkeypatch.setattr(qwen3, "ttnn", SimpleNamespace(pad=pad_value, slice=slice_value))
    monkeypatch.setattr(
        qwen3,
        "ttml",
        SimpleNamespace(
            autograd=SimpleNamespace(create_tensor=GraphTensor),
            ops=SimpleNamespace(reshape=SimpleNamespace(slice=slice_with_grad)),
        ),
    )
    model = SimpleNamespace(
        tok_emb=embed,
        blocks=[],
        ln_fc=lambda x: x,
        fc=lambda x: x,
        _snapshot=lambda x, *_: x,
    )

    output = qwen3.Qwen3.forward(model, GraphTensor((1, 1, 1, seq_len)), mask=None)
    assert output.shape() == (1, 1, seq_len, 64)

    output.backward()
    assert weight.grad_initialized

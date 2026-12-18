# SPDX-License-Identifier: Apache-2.0
"""Probe the three endpoints under one trace using saved, fixed last-layer residuals."""

from types import SimpleNamespace

import torch

import ttnn

from ...serving.sampler.device import Sampler
from ...serving.sampler.probe import check, upload
from ...serving.sampler.reference import VOCAB, pick
from ..dense import HIDDEN, flat, ring
from ..probe import traced_us


def validate(mesh, head, embedding, last, table, batch):
    print(f"feedback B{batch} setup", flush=True)
    sampler = Sampler(mesh)
    sampler.configure(
        SimpleNamespace(
            seed=[2**60 + r for r in range(batch)],
            top_p=[1.0] * batch,
            top_k=[VOCAB] * batch,
            temperature=[1.0] * batch,
            min_p=[0.005] * batch,
        ),
        reset=True,
    )
    tokens = upload(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32)
    start = torch.full((32,), -1, dtype=torch.int32)
    start[:batch] = torch.arange(32767, 32767 + batch)
    positions = upload(mesh, start.reshape(1, 32), ttnn.int32)
    residual = flat(mesh, 9 * batch, last[:batch])
    next_residual = flat(mesh, 9 * batch)
    project, logits = head.bind(residual, batch)
    sample = sampler.bind(logits, tokens, positions, batch)
    lookup = embedding.bind(tokens, next_residual, batch)

    def step():
        project()
        sample()
        lookup()

    def verify(count):
        pos = start + count * (start >= 0).int()
        check("positions", positions, pos)
        expected = pick(scores, sampler.host_params, pos - 1)
        check("tokens", tokens, expected)
        reference = table[expected[:batch]].unsqueeze(1).expand(batch, 3, HIDDEN).flatten()
        for shard in ttnn.get_device_tensors(next_residual):
            observed = ring.tile_rows_to_flat(ttnn.to_torch(shard), reference.numel())
            torch.testing.assert_close(observed, reference, rtol=0, atol=0)

    step()
    scores = torch.cat([ttnn.to_torch(t).reshape(batch, 65536) for t in ttnn.get_device_tensors(logits)], 1)
    verify(1)
    us = traced_us(mesh, step, group=4)
    # Account for whether trace capture itself advances the device position.
    count = int(ttnn.to_torch(ttnn.get_device_tensors(positions)[0]).flatten()[0]) - int(start[0])
    assert count in (194, 198)
    verify(count)
    print(f"feedback B{batch} {us:.3f} us, step {count} token, position and embedding exact", flush=True)

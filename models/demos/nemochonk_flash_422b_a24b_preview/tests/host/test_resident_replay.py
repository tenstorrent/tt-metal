# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate standalone stage boundaries and projection controls."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import value_projections
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers import resident_replay as resident


@pytest.mark.parametrize("width", [1, 4])
def test_first_chunk_streams_preserve_lane_row_and_column_order(monkeypatch, width, expect_error):
    monkeypatch.setattr(resident, "CHUNK", 8)
    x = torch.arange(width * 8 * 3 * 5632).view(width, 8, 3, 5632)
    # Concatenate rows in SP order, with all TP shards side by side.
    by_row = []
    for r in range(4):
        by_lane = []
        for lane in x:
            prefix = lane[2 * r : 2 * r + 2]
            by_lane.append(torch.cat([t.reshape(2, -1) for t in prefix.chunk(4, dim=2)], dim=-1))
        by_row.append(torch.cat(by_lane))
    packed = torch.cat(by_row)
    for live in (1, 5, 8):
        assert torch.equal(resident.first_chunk_streams(packed, width, live), x[:, :live])
    for w, n in ((2, 8), (width, 0), (width, 9), (5 - width, 5)):
        with expect_error(ValueError, "complete device chunks"):
            resident.first_chunk_streams(packed, w, n)


@pytest.mark.parametrize("rank", [0, 1])
def test_replay_enters_at_tokens_or_current_seam(tmp_path, rank, monkeypatch):
    start = resident.CHUNK
    chunk = PrefillChunk(11, start, start + 2)
    rows = torch.arange(6 * 5632, dtype=torch.float32).reshape(6, -1)
    if rank:
        # Only the current boundary is present. A hard-coded chunk zero must fail.
        save_file({"in": rows}, tmp_path / f"{start}-L26.safetensors")
    loaded = []

    def upload(tensor, **kwargs):
        loaded.append((kwargs["mesh_mapper"], kwargs["layout"]))
        return tensor

    fake = SimpleNamespace(
        from_torch=upload,
        ShardTensor2dMesh=lambda mesh, mesh_shape, dims: dims,
        uint32="uint32",
        bfloat16="bf16",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
    )
    monkeypatch.setattr(resident, "ttnn", fake)
    stage = SimpleNamespace(layout=SimpleNamespace(layers=list(range(26 * rank, 26 * (rank + 1)))))
    state = object()

    def forward(x, carry, *, chunks, prefix_lengths, after_layer):
        assert state is carry and chunks == [chunk] and prefix_lengths == {11: start}
        if rank:
            assert loaded == [((2, 3), "tile")]
            expected = rows.reshape(2, 3, 4, 1408).transpose(1, 2).reshape(2, -1)
            assert torch.equal(x[0, 0, :2], expected)
        else:
            assert loaded == [((2, None), "row")]
            assert x.shape == (1, 1, resident.CHUNK)
            assert x.flatten()[:4].tolist() == [8, 5, 8, 5]
        for i in stage.layout.layers:
            after_layer(i, x)
        return x, {11: start + 2}

    model = SimpleNamespace(stage=stage, forward=forward)
    seen = []
    resident.run_stage_chunk(None, model, state, tmp_path, chunk, [8, 5], lambda layer, _: seen.append(layer))
    assert seen == list(stage.layout.layers)


def test_value_controls_use_transposed_weights_and_independent_fp8_groups(expect_error):
    import ttnn
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import fp8_roundtrip

    g = torch.Generator().manual_seed(19)
    weight = torch.randn(256, 64, generator=g).bfloat16()
    weight[128:] *= 32
    streams = torch.randn(12, 64, generator=g).bfloat16()
    ref = SimpleNamespace(
        H=64,
        S=3,
        w={23: {"attention.wv.weight": weight}},
        component=lambda layer, name: lambda ctx, x: x[::3] - x[1::3] * 0.2,
    )
    values = value_projections(ref, 23, streams)
    norm = streams[::3].float() - streams[1::3].float() * 0.2
    incoming = norm @ weight.float().T
    packed = ttnn.from_torch(weight.T.contiguous().float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    projection = (norm.bfloat16().float() @ ttnn.to_torch(packed).float()).bfloat16().float()
    assert not torch.equal(projection, incoming)
    torch.testing.assert_close(values["incoming"], incoming)
    torch.testing.assert_close(values["projection"], projection)
    for actual, target in [("cache_only", incoming), ("packed", projection)]:
        torch.testing.assert_close(values[actual], torch.cat([fp8_roundtrip(t) for t in target.chunk(2, dim=1)], dim=1))
    with expect_error(ValueError, "complete residual streams"):
        value_projections(ref, 23, streams[:-1])

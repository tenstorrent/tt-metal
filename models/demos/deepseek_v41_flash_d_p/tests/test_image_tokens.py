# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Image tokens (tt/image_tokens.py) on a mesh, no model load: the rows a chunk's images write over its embeddings, and
the MoE head's router bias per token."""

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.common.prefill.prefill_chunk import MediaRef
from models.demos.deepseek_v41_flash_d_p.tt.image_tokens import (
    ChunkImages,
    ImageMask,
    ImageSplice,
    clip_spans,
    image_rows,
    owned_mask,
)

H = 5120


def _spans(chunk: int):
    """Chunk start -> the images of the prompt that overlap it: one begun before, short ones, one running past."""
    return {
        0: [(0, 1), (5, 37), (chunk // 2 - 3, chunk // 2 + 300)],
        chunk: [(chunk - 100, chunk + 77), (chunk + 78, chunk + 90), (2 * chunk - 40, 2 * chunk + 500)],
        chunk + 96: [(chunk + 200, chunk + 1224)],
    }


def test_owned_mask_is_chip_linear():
    m = owned_mask([(100, 103), (164, 400)], 96, 256, 4)
    assert m.shape == (8, 1, 1, 32)
    assert m.flatten().nonzero().flatten().tolist() == [4, 5, 6] + list(range(68, 256))


def test_image_rows_checks_the_value():
    from models.demos.deepseek_v41_flash.multimodal.format import HEADER_NBYTES, Header, stored_nbytes

    buf = bytearray(stored_nbytes(8))
    Header("image", (2, 2)).write(memoryview(buf))
    buf[HEADER_NBYTES] = 7
    rows = image_rows(b"k", memoryview(buf), H)
    assert rows.shape == (8, H) and rows[0, 0] == 7
    assert isinstance(image_rows(b"k", memoryview(buf)[: -2 * H], H), ValueError)


@mesh_parametrize(timeout_s=900)
def test_splice_matches_the_host(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    chunk, (sp, tp) = 2048, tuple(mesh_device.shape)
    splice = ImageSplice(mesh_device, H, chunk)
    g = torch.Generator().manual_seed(0)
    for start, spans in _spans(chunk).items():
        emb = torch.randn(chunk, H, generator=g).to(torch.bfloat16)
        refs = [MediaRef(0, a, b, bytes([i]) * 32) for i, (a, b) in enumerate(spans)]
        rows = {r.media_key: torch.randn(r.num_tokens, H, generator=g).to(torch.bfloat16) for r in refs}
        end = start + chunk - 17  # (the chunk's pad rows keep their embedding)
        want = emb.clone()
        for r in refs:
            for a, b in clip_spans([r], start, end):
                want[a - start : b - start] = rows[r.media_key][a - r.start_pos : b - r.start_pos]
        splice.stage(refs, lambda r: rows[r.media_key].view(torch.int16).numpy().view(np.uint16), start, end)
        dims = dict(mesh_shape=(sp, tp), dims=(2, 3))
        e = ttnn.from_torch(
            emb.reshape(1, 1, chunk, H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, **dims),
        )
        out = splice.apply(e)
        got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, **dims)).reshape(chunk, H)
        assert torch.equal(got.to(torch.bfloat16), want), start
        ttnn.deallocate(out)
        ttnn.deallocate(e)


@pytest.mark.parametrize("columns", [True, False])
@pytest.mark.parametrize("chunk", [2048, 4096])
@mesh_parametrize(timeout_s=1500)
def test_router_bias_per_token(mesh_device, chunk, columns):
    """Each token routed with the bias its mask picks: bit-identical to the head run with that bias for every token."""
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests.moe_block.test_shared_scatter_columns import DS41, Head, _weights

    w = _weights(DS41, 7)
    g = torch.Generator().manual_seed(3)
    w["bias"] = torch.randn(DS41.E, generator=g) * 0.08
    w_vl = dict(w, bias=w["bias"] + torch.randn(DS41.E, generator=g) * 0.1)
    x = torch.randn(chunk, DS41.H, generator=g).to(torch.bfloat16)
    image = Head(mesh_device, chunk, columns, w_vl)
    try:
        image.se(x)
        as_image = image.routing
    finally:
        image.close()  # (one head's arena fits L1 at a time)
    text = Head(mesh_device, chunk, columns, w)
    if text.row_blocks != 1:
        text.close()
        pytest.skip(f"{text.row_blocks} row blocks: no per-token bias")
    lanes = lambda b: ttnn.from_torch(  # noqa: E731
        b.reshape(1, 1, -1, 1).repeat(1, 1, 1, 32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    bias, bias_vl = lanes(w["bias"]), lanes(w_vl["bias"])
    mask = ImageMask(mesh_device, chunk)
    try:
        se = text.se(x)
        as_text = text.routing
        assert float((as_text != as_image).any(-1).float().mean()) > 0.9  # (the two biases do route differently)
        for start, spans in _spans(chunk).items():
            t = ttnn.where(mask.write(spans, start), bias_vl, bias, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            got_se = text.se(x, {"router_bias": t})
            is_image = owned_mask(spans, start, chunk, mask.chips).flatten().bool()
            want = torch.where(is_image[:, None], as_image, as_text)
            wrong = (text.routing != want).any(-1).nonzero().flatten().tolist()
            assert not wrong, f"start {start}: {len(wrong)} rows, first {wrong[:8]}"
            assert torch.equal(got_se, se)
            ttnn.deallocate(t)
        text.se(x)  # (and the plain bias again after it)
        assert torch.equal(text.routing, as_text)
    finally:
        text.close()


def test_zero_rows_for_the_warm_up():
    ref = MediaRef(0, 3, 9, bytes(32))
    assert ChunkImages.zeros([ref], H).rows_of(ref).shape == (6, H)

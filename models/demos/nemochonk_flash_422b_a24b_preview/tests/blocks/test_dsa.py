# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.dsa_attention import FlashDsa
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import AttentionCache


def _check_projected_rows(block, x, device_input, weights):
    """Check SP-major, TP-minor row ownership and each projection before KV packing."""
    composer = ttnn.ConcatMesh2dToTensor(block.mesh, mesh_shape=(4, 4), dims=(0, 1))
    query, kv = block._project(device_input)

    def rows(t):
        return ttnn.to_torch(t, mesh_composer=composer).reshape(16, 160, -1).float()

    try:
        v, k = rows(kv).split(256, dim=-1)
        for name, got in (("wq", rows(query)), ("wv", v), ("wk", k)):
            expected = x.float() @ weights[f"attention.{name}.weight"].T.float()
            expected = expected.view_as(got)
            rel = (got - expected).flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
            assert torch.all(rel <= 0.10), (name, rel.tolist())
            x1, x2 = got.flatten(1), expected.flatten(1)
            pcc = torch.nn.functional.cosine_similarity(
                x1 - x1.mean(dim=1, keepdim=True), x2 - x2.mean(dim=1, keepdim=True), dim=1
            )
            assert torch.all(pcc >= 0.995), (name, pcc.tolist())
    finally:
        ttnn.deallocate(query)
        ttnn.deallocate(kv)


@pytest.mark.parametrize("gather_qkv", [False, True], ids=["scatter", "gather"])
@stage_mesh
def test_two_chunks(mesh_device, device_params, request, monkeypatch, gather_qkv):
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[3]
    )
    request.addfinalizer(ref.ckpt.close)
    block = FlashDsa(
        mesh,
        ref.cfg,
        ref.w[3],
        layer_idx=3,
        first_layer_idx=3,
        layer_num=1,
        seq_len=5120,
        slots=2,
        gather_qkv=gather_qkv,
    )
    request.addfinalizer(block.release_sparse_mla_overlap_manager)
    cache = AttentionCache.allocate(mesh, extent=5120, layers=1, slots=2)
    gathered = AttentionCache.allocate(mesh, extent=5120, layers=1, slots=2)
    assert cache.kvpe.storage.dtype == ttnn.fp8_e4m3 and cache.kvpe.storage.layout == ttnn.ROW_MAJOR_LAYOUT
    assert cache.index_key.dtype == ttnn.bfloat8_b and cache.index_key.layout == ttnn.TILE_LAYOUT
    print(
        "Flash cache page sizes",
        cache.kvpe.storage.buffer_aligned_page_size(),
        cache.index_key.buffer_aligned_page_size(),
        flush=True,
    )
    state = ref.new_state(5120)
    g = torch.Generator().manual_seed(923)

    def read_pages(tensor):
        host = striped_cache_to_host(tensor, mesh, sp_axis=0)
        return host.contiguous().view(torch.uint8) if tensor.dtype == ttnn.fp8_e4m3 else host

    def snapshot(slot):
        return [read_pages(t)[slot].clone() for t in (cache.kvpe.storage, cache.index_key)]

    untouched = snapshot(0)
    for start, length in ((0, 2560), (2560, 2560), (0, 672), (672, 2560), (3232, 641)):
        order = rotate_chunk_tokens(list(range(2560)), start, 4)
        x = torch.randn(2560, 5632, dtype=torch.bfloat16, generator=g)
        dev = ttnn.from_torch(
            x[order].view(1, 1, 2560, -1),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)),
        )
        if (start, length) in ((0, 2560), (672, 2560)):
            _check_projected_rows(block, x[order], dev, ref.w[3])
        # Keep an independent cache with the original TP gather. Compare all
        # 16 shards, the slot not written and the tail cleared for D-gen.
        with monkeypatch.context() as baseline:
            baseline.setattr(block, "_direct_kv_write", False)
            ttnn.deallocate(block.write_kv(dev, gathered, 1, start, start + length))
        out = block(dev, cache, slot=1, start=start, end=start + length)
        assert torch.equal(read_pages(cache.kvpe.storage), read_pages(gathered.kvpe.storage))
        got = (
            ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)))
            .reshape(2560, -1)
            .float()
        )
        got = got[torch.tensor(order).argsort()][:length]
        ctx = ref.chunk_context(3, start, length, state)
        ids = ref.component(3, "indexer")(ctx, x[:length].float())
        expected = ref.component(3, "attention")(ctx, x[:length].float(), ids)
        error = (got - expected).norm() / expected.norm()
        pcc = torch.corrcoef(torch.stack([got.flatten(), expected.flatten()]))[0, 1]
        print("Flash DSA", start, pcc.item(), error.item())
        assert pcc >= 0.99 and error <= 0.10
        if start == 672:
            # Global rows [3200,3360) map to the second local stripe of SP1/TP0.
            for tensor in (cache.kvpe.storage, cache.index_key):
                rows = read_pages(tensor)[1].chunk(16)[4]
                assert rows[160:192].count_nonzero()
                assert not rows[192:288].count_nonzero()
                assert rows[288:320].count_nonzero()
        assert all(torch.equal(a, b) for a, b in zip(untouched, snapshot(0), strict=True))

    # Reuse the other slot for a partial prompt. Padding cannot affect the valid output.
    x = x[order]
    previous = snapshot(1)
    block(dev, cache, slot=0, start=0, end=2560)
    n = 641
    ctx = ref.chunk_context(3, 0, n, ref.new_state(n))
    ids = ref.component(3, "indexer")(ctx, x[:n].float())
    expected = ref.component(3, "attention")(ctx, x[:n].float(), ids)
    for fixed_ids in (False, True):
        indices = None
        if fixed_ids:
            padded = torch.nn.functional.pad(ids, (0, 0, 0, 2560 - n), value=-1).int()
            indices = ttnn.from_torch(
                padded.reshape(4, 4, 160, 2048),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
            )
        out = block(dev, cache, slot=0, start=0, end=n, indices=indices)
        got = (
            ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3)))
            .reshape(2560, -1)
            .float()[:n]
        )
        error = (got - expected).norm() / expected.norm()
        print("Flash DSA tail", fixed_ids, error.item())
        assert error <= 0.10
        assert all(torch.equal(a, b) for a, b in zip(previous, snapshot(1), strict=True))
        for tensor in (cache.kvpe.storage, cache.index_key):
            # Position 640 is the first row on SP 1, TP 0.
            rows = read_pages(tensor)[0].chunk(16)[4]
            assert rows[0].count_nonzero()
            assert not rows[1:128].count_nonzero()
            assert rows[128].count_nonzero()

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import assert_index_selection
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_block, stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.dsa_data import global_ids
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.projection_plans import selected_rows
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
            check_block(name, got, expected, pcc=0.995, slice_dim=0)
    finally:
        ttnn.deallocate(query)
        ttnn.deallocate(kv)


@stage_mesh
def test_two_chunks(mesh_device, device_params, request, monkeypatch, layer_reference):
    mesh = mesh_device
    ref = layer_reference(3)
    block = FlashDsa(
        mesh,
        ref.cfg,
        ref.w[3],
        layer_idx=3,
        first_layer_idx=3,
        layer_num=1,
        seq_len=5120,
        slots=2,
    )
    request.addfinalizer(block.release_sparse_mla_overlap_manager)
    index = block.indexer
    assert index._idx_wq_b.dtype == index._idx_wk.dtype == ttnn.bfloat16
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
        dev = chunk_to_device(mesh, x[order][None, None], (2, 3))
        if (start, length) in ((0, 2560), (672, 2560)):
            _check_projected_rows(block, x[order], dev, ref.w[3])
        # Keep an independent cache with the original TP gather. Compare all
        # 16 shards, the slot not written and the tail cleared for D-gen.
        full = length == 2560 and start % 2560 == 0
        with monkeypatch.context() as baseline:
            baseline.setattr(block, "_direct_kv_write", False)
            ttnn.deallocate(block.write_kv(dev, gathered, 1, start, start + length))
            if full:
                baseline.setattr(index, "_sequence_sharded_keys", False)
                index.write_k(
                    dev, 640, start, cache_user_id=1, index_kbuf=gathered.index_key, actual_end=start + length
                )
        with selected_rows(block if full else None) as picks:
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
        if full:
            assert picks[0].dtype == ttnn.uint32
            selected = global_ids(mesh, picks.pop()).reshape(length, -1)
            recall = assert_index_selection(ids, selected, start_pos=start, recall_threshold=0.95)
            assert recall.min() >= 0.925
            # The former TP gather reduces in a different order. Compare each BFP8_B key and every untouched row.
            direct, previous = (read_pages(t.index_key)[1].float() for t in (cache, gathered))
            rows = previous.norm(dim=-1)
            assert int((rows > 0).sum()) == start + length
            assert torch.equal(direct[rows == 0], previous[rows == 0])
            assert ((direct - previous).norm(dim=-1) / rows.clamp_min(1e-12)).max() <= 0.10
            assert torch.corrcoef(torch.stack([direct.flatten(), previous.flatten()]))[0, 1] >= 0.99
        expected = ref.component(3, "attention")(ctx, x[:length].float(), ids)
        check_block(f"DSA at {start}", got, expected)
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
        if fixed_ids:
            padded = torch.nn.functional.pad(ids, (0, 0, 0, 2560 - n), value=-1).int()
            indices = ttnn.from_torch(
                padded.reshape(4, 4, 160, 2048),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
            )
            monkeypatch.setattr(block.indexer, "finalize_distribution", lambda *_: indices)
        out = block(dev, cache, slot=0, start=0, end=n)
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

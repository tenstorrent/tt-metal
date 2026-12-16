# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/expand.py (device block -> token expansion) equals the host bring-up path bit for bit, and a new chunk start adds
no programs. Block ids are drawn like the indexer's top-k: distinct per row, the row's own block always present,
0xFFFFFFFF sentinels when fewer than K blocks are visible (the first chunk)."""

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_y_device_params
from models.demos.minimax_m4.reference.golden import load_config
from models.demos.minimax_m4.tt.expand import expand_blocks, row_positions, token_offsets

SENT = 0xFFFFFFFF


def _host_expand(ids, pos, block):
    """chunked._expand_chunk's host math: x16 + offset, causal clamp, full sort."""
    valid = ids != SENT
    tok = ids[..., None] * block + torch.arange(block)
    ok = valid[..., None] & (tok <= pos.reshape(-1)[:, None, None])
    return torch.where(ok, tok, torch.full_like(tok, SENT)).reshape(ids.shape[0], -1).sort(dim=-1).values


def _draw_ids(pos, k, block, gen):
    rows = []
    for p in pos.reshape(-1).tolist():
        cur = p // block
        r = torch.cat([torch.tensor([cur]), torch.randperm(cur, generator=gen)[: k - 1]])
        if r.numel() < k:
            r = torch.cat([r, torch.full((k - r.numel(),), SENT)])
        rows.append(r[torch.randperm(k, generator=gen)])
    return torch.stack(rows).to(torch.int64)


@pytest.mark.parametrize("chunk", [2048, 5120], ids=["C2048", "C5120"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_m4_device_expand(mesh_device, device_params, chunk):
    cfg = load_config()
    sp = mesh_device.shape[0]
    cl, k, b = chunk // sp, cfg.topk_blocks, cfg.block
    gen = torch.Generator().manual_seed(5)
    offs = token_offsets(mesh_device, k, b)
    progs = None
    for start in (0, 4 * chunk, 25 * chunk, 4 * chunk + 7 * 128):  # the last: a rotated (128-aligned) start
        pos = torch.tensor(rotated_chunk_positions(start, sp, cl), dtype=torch.long)
        ids = _draw_ids(pos, k, b, gen)
        # int64 -> int32 wraps 0xFFFFFFFF to -1: the same bits as the uint32 sentinel (as chunked._expand_chunk does)
        dev_ids = ttnn.from_torch(
            ids.reshape(sp, 1, cl, k).to(torch.int32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None)),
        )
        out = expand_blocks(dev_ids, row_positions(mesh_device, pos), offs, b)
        got = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1)))
        got = got.to(torch.int64).reshape(sp * cl, -1) & 0xFFFFFFFF
        ref = _host_expand(ids, pos, b)
        bad = (got != ref).any(dim=-1)
        assert not bad.any(), (
            f"start {start}: {int(bad.sum())} of {bad.numel()} rows differ; first row "
            f"{int(bad.nonzero()[0])}: got {got[bad][0][:24].tolist()} ref {ref[bad][0][:24].tolist()}"
        )
        n = mesh_device.num_program_cache_entries()
        if progs is not None:
            assert n == progs, f"start {start} added {n - progs} programs (expansion must not depend on the start)"
        progs = n


def _host_mask(pos, nb, block):
    """chunked.M4ChunkedAttention.chunk_mask's host math, [rows, nb]."""
    p = pos.reshape(-1)
    cur = p // block
    b = torch.arange(nb)
    m = torch.full((p.shape[0], nb), -float("inf"))
    m[(b[None] >= 1) & (b[None] < cur[:, None])] = 0.0
    m[:, 0] = 1.0e30
    m[torch.arange(p.shape[0]), cur] = 1.0e30
    return m


@pytest.mark.parametrize("chunk, slabs", [(2048, 4), (5120, 8)], ids=["C2048-B4", "C5120-B8"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_m4_device_mask(mesh_device, device_params, chunk, slabs):
    """Device mask + topk + device expand == host mask + topk + host expand (the selected token ids, bit for bit),
    for every chunk index of a `slabs`-slab bucket (incl. chunk 0, where rows see < 128 blocks)."""
    from models.demos.minimax_m4.tt.expand import apply_block_mask, block_row_consts, row_blocks

    cfg = load_config()
    sp = mesh_device.shape[0]
    cl, k, b = chunk // sp, cfg.topk_blocks, cfg.block
    nb = slabs * chunk // b
    shard = lambda t, **kw: ttnn.from_torch(
        t,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,  # noqa: E731
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None)),
        **kw,
    )
    comp = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1))
    barange, forced0 = block_row_consts(mesh_device, nb)
    offs = token_offsets(mesh_device, k, b)
    gen = torch.Generator().manual_seed(7)
    progs = None
    for kk in range(slabs):
        start = kk * chunk
        pos = start + torch.arange(sp)[:, None] * cl + torch.arange(cl)[None, :]
        scores = torch.randn(sp, 1, cl, nb, generator=gen).to(torch.bfloat16)
        s_dev = shard(scores, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        # host path (the bring-up chunk forward): bf16 scores + bf16 host mask -> device topk -> host expand
        hm = shard(_host_mask(pos, nb, b).reshape(sp, 1, cl, nb), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ids_h = ttnn.experimental.topk_large_indices(ttnn.to_layout(ttnn.add(s_dev, hm), ttnn.ROW_MAJOR_LAYOUT), k=k)
        ids_h = ttnn.to_torch(ids_h, mesh_composer=comp).to(torch.int64).reshape(sp * cl, k) & 0xFFFFFFFF
        ref = _host_expand(ids_h, pos, b)
        # device path
        masked = apply_block_mask(s_dev, row_blocks(mesh_device, pos, b), barange, forced0)
        ids_d = ttnn.experimental.topk_large_indices(ttnn.to_layout(masked, ttnn.ROW_MAJOR_LAYOUT), k=k)
        tok = expand_blocks(ids_d, row_positions(mesh_device, pos), offs, b)
        got = ttnn.to_torch(tok, mesh_composer=comp).to(torch.int64).reshape(sp * cl, -1) & 0xFFFFFFFF
        bad = (got != ref).any(dim=-1)
        assert not bad.any(), (
            f"chunk {kk}: {int(bad.sum())}/{bad.numel()} rows differ; first row "
            f"{int(bad.nonzero()[0])}: got {got[bad][0][:24].tolist()} ref {ref[bad][0][:24].tolist()}"
        )
        n = mesh_device.num_program_cache_entries()
        if progs is not None:
            assert n == progs, f"chunk {kk} added {n - progs} programs"
        progs = n

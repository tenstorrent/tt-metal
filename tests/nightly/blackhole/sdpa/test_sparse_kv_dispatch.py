# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_kv_dispatch: the KV rows every chip's top-k needs, sent over store-and-forward trees into the full-size
gather buffer at their owner-major pages (KV_DISPATCH_2D_PLAN.md).

Exactness: on every chip, every page a needed row maps to equals the cache's row (the owner-major layout is the chips'
cache shards concatenated in row-major chip order, which is what high_bw_all_gather writes)."""

import os

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_push import dispatch_grids
from tests.nightly.blackhole.sdpa.kvd2d_routing import Routing

TOPK, STRIPE = 2048, 160
GLM_QUERY_ROWS = 160  # a chip's query rows of a GLM-5.3 chunk (5120 on 8x4)

_ROUTER = ttnn.FabricRouterConfig()
_ROUTER.max_packet_payload_size_bytes = int(
    os.environ.get("KVD_PAYLOAD", 12352)
)  # GLM-5.3 mesh (moe_fabric_payload_size)
_TORUS_XY = {
    "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    "l1_small_size": 2048,
    "trace_region_size": 64 * 1024 * 1024,
    "fabric_router_config": _ROUTER,
}

# every 2D fabric the dispatch supports, with the axes it wraps (wrap_x: along a mesh row, wrap_y: along a column)
_FABRICS = {
    "torus_xy": (ttnn.FabricConfig.FABRIC_2D_TORUS_XY, True, True),
    "torus_x": (ttnn.FabricConfig.FABRIC_2D_TORUS_X, True, False),
    "torus_y": (ttnn.FabricConfig.FABRIC_2D_TORUS_Y, False, True),
    "mesh_2d": (ttnn.FabricConfig.FABRIC_2D, False, False),
}


# (KVD_MESH=4,4: the 4x4 carve, run through its mesh graph descriptor)
_MESH = tuple(int(x) for x in os.environ.get("KVD_MESH", "8,4").split(","))


def _fabric_params(name):
    return {**_TORUS_XY, "fabric_config": _FABRICS[name][0]}


def _grid(mesh_device):
    g = mesh_device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


class Dispatch:
    """Owns the dispatch's buffers and semaphores for one mesh, cache size and row format."""

    def __init__(self, mesh_device, max_rows, width, dtype, links=2):
        self.mesh_device, self.max_rows, self.links = mesh_device, max_rows, links
        n = mesh_device.get_num_devices()
        common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)
        zeros = ttnn.from_torch(
            torch.zeros(1, 1, max_rows, width, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            mesh_mapper=replicate,
            **common,
        )
        self.output = zeros if dtype == ttnn.bfloat16 else ttnn.typecast(zeros, dtype)
        slot_bytes = ttnn._ttnn.operations.experimental.sparse_kv_push_inbox_slot_bytes(max_rows, STRIPE, n)
        # the inbox (every chip's plan slice for this owner) in L1, interleaved: the planners read ~32 x 64 B lines a
        # word from it
        self.inbox = ttnn.from_torch(
            torch.zeros(1, 1, n, slot_bytes // 4, dtype=torch.int32),
            dtype=ttnn.uint32,
            mesh_mapper=replicate,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        self.sems = self._semaphores()
        ttnn.synchronize_device(mesh_device)

    def _semaphores(self):
        mesh_device = self.mesh_device
        grid = _grid(mesh_device)
        return [ttnn.create_global_semaphore(mesh_device, grid, 0, ttnn.BufferType.L1_SMALL) for _ in range(4)]

    def plan(self, indices, chunk_start):
        table, _ = ttnn.experimental.sparse_push_plan(
            indices,
            stripe_chunk=STRIPE,
            max_rows=self.max_rows,
            page_bytes=self.output.buffer_aligned_page_size(),
            chunk_start=chunk_start,
            owner_major=True,
        )
        return table

    def variant(self, tag):
        """The persistent words of another program variant (another grid or placement: one set a variant, as the
        model's dispatch_semaphores)."""
        if not hasattr(self, "_variants"):
            self._variants = {}
        if tag not in self._variants:
            sems = self._semaphores()
            self._variants[tag] = dict(
                fence_semaphore=sems[0], arrived_semaphore=sems[1], credit_semaphore=sems[2], inbox_semaphore=sems[3]
            )
        return self._variants[tag]

    def replay_buffer(self):
        if not hasattr(self, "_replay"):
            spec = ttnn.experimental.sparse_kv_dispatch_replay_spec(self.mesh_device, self.max_rows, STRIPE)
            self._replay = ttnn.allocate_tensor_on_device(spec, self.mesh_device)
        return self._replay

    def __call__(self, cache, table, slot=0, **kw):
        args = dict(
            output_tensor=self.output,
            table=table,
            inbox=self.inbox,
            stripe_chunk=STRIPE,
            max_rows=self.max_rows,
            fence_semaphore=self.sems[0],
            arrived_semaphore=self.sems[1],
            credit_semaphore=self.sems[2],
            inbox_semaphore=self.sems[3],
            num_links=self.links,
            batch_index=slot,
        )
        args.update(kw)
        return ttnn.experimental.sparse_kv_dispatch(cache, **args)


def _top_rows(mesh_device):
    """The model's dispatch grid (sparse_kv_push.dispatch_grids for GLM-5.3's 160 query rows a chip)."""
    return dispatch_grids(mesh_device.compute_with_storage_grid_size(), GLM_QUERY_ROWS)[1]


def _cache(mesh_device, slots, rows, kv_fmt, seed):
    gen = torch.Generator().manual_seed(seed)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    shard = ttnn.ShardTensorToMesh(mesh_device, dim=2)
    if kv_fmt == "bf16":
        host = torch.randn(slots, 1, rows, 576, generator=gen).to(torch.bfloat16)
        return ttnn.from_torch(host, dtype=ttnn.bfloat16, mesh_mapper=shard, **common), 576, ttnn.bfloat16
    latent = torch.randn(slots, 1, rows, 512, generator=gen).to(torch.bfloat16)
    rope = torch.randn(slots, 1, rows, 64, generator=gen).to(torch.bfloat16)
    fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
        ttnn.from_torch(latent, dtype=ttnn.bfloat16, mesh_mapper=shard, **common), round_scale_to_power_of_two=True
    )
    cache = ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(
        fp8, scales, ttnn.from_torch(rope, dtype=ttnn.bfloat16, mesh_mapper=shard, **common)
    )
    return cache, 656, ttnn.fp8_e4m3


def _touched(mesh_shape, natural, max_rows, wrap_x=True, wrap_y=True):
    """Per chip, the pages the dispatch may write: rows it needs, and rows its trees relay through it."""
    R, C = mesh_shape
    n = R * C
    rt = Routing(R, C, wrap_x and C >= 3, wrap_y and R >= 3)
    masks = {}
    for i in range(n):
        u = np.unique(natural[i].ravel())
        for g in u[(u >= 0) & (u < max_rows)].tolist():
            masks[g] = masks.get(g, 0) | (1 << i)
    touched = [set() for _ in range(n)]
    for g, mk in masks.items():
        o = (g // STRIPE) % n
        page = o * (max_rows // n) + (g // STRIPE // n) * STRIPE + g % STRIPE
        for i in range(n):
            if mk >> i & 1:
                touched[i].add(page)
        m = mk & ~(1 << o)
        if m:
            edges, _ = rt.tree(o, m, rt.order_of(o, m, g), g)
            for _, (r, c) in edges:
                touched[r * C + c].add(page)
    return touched


def _as_bits(t):
    """Raw bits of a host tensor read back from device (exact compare, NaN payloads included)."""
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t.view(torch.int32)


# KVD_FAST_CHECK=1 (default): compare per-row checksums computed on device (each row's sum and its column-weighted
# sum, the same device arithmetic on both sides, so identical rows give identical checksums) instead of reading every
# chip's whole buffer back; KVD_FAST_CHECK=0: the bitwise compare of every row.
_FAST = os.environ.get("KVD_FAST_CHECK", "1") == "1"
_WEIGHTS = {}


def _row_sums(mesh_device, t, concat_dim):
    """[.., rows, 2] host float32 checksums of every row of `t` (bf16 view), chips concatenated along concat_dim."""
    b = t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
    tl = ttnn.to_layout(b, ttnn.TILE_LAYOUT)
    key = (id(mesh_device), tl.shape[-1])  # (a mesh reopened with another fabric is another device)
    w = _WEIGHTS.get(key)
    if w is None:
        gen = torch.Generator().manual_seed(77)
        w = _WEIGHTS[key] = ttnn.from_torch(
            torch.rand(1, 1, 1, tl.shape[-1], generator=gen).to(torch.bfloat16) + 0.5,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
    s1 = ttnn.sum(tl, dim=3, keepdim=True)
    s2 = ttnn.sum(ttnn.multiply(tl, w), dim=3, keepdim=True)
    comp = ttnn.ConcatMeshToTensor(mesh_device, dim=concat_dim)
    h = torch.cat(
        [ttnn.to_torch(x, mesh_composer=comp)[..., :1].to(torch.float32) for x in (s1, s2)], dim=-1
    )  # [.., rows, 2]
    for x in (tl, s1, s2) + ((b,) if b is not t else ()):
        ttnn.deallocate(x)
    return h


def _check(mesh_device, d, cache, slot, natural):
    n = mesh_device.get_num_devices()
    if _FAST:
        cs = _row_sums(mesh_device, cache, 2)[slot, 0]
        sums = _row_sums(mesh_device, d.output, 0)[:, 0]
        bad = 0
        for i in range(n):
            need = np.unique(natural[i].ravel())
            need = need[(need >= 0) & (need < d.max_rows)]
            pages = torch.from_numpy(
                ((need // STRIPE % n) * (d.max_rows // n) + (need // STRIPE // n) * STRIPE + need % STRIPE).astype(
                    np.int64
                )
            )
            miss = int((sums[i][pages] != cs[pages]).any(dim=1).sum())
            if miss:
                logger.error(f"chip {i}: {miss} of {len(pages)} needed rows wrong (checksums)")
            bad += miss
        return bad
    # fp8 has no single-device to_torch: compare both sides after the same on-device typecast to bf16
    as_bf16 = lambda t: t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
    cache_all = ttnn.to_torch(as_bf16(cache), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))[slot, 0]
    outs = ttnn.get_device_tensors(as_bf16(d.output))
    bad = 0
    for i in range(n):
        need = np.unique(natural[i].ravel())
        need = need[(need >= 0) & (need < d.max_rows)]
        pages = (need // STRIPE % n) * (d.max_rows // n) + (need // STRIPE // n) * STRIPE + need % STRIPE
        got = ttnn.to_torch(outs[i])[0, 0]
        p = torch.from_numpy(pages.astype(np.int64))
        g, e = _as_bits(got[p].to(torch.float32)), _as_bits(cache_all[p].to(torch.float32))
        miss = (g != e).any(dim=1)
        bad += int(miss.sum())
        if miss.any():
            zero = (got[p][miss].abs().sum(dim=1) == 0).sum()
            if os.environ.get("KVD_DEBUG") and i < 2:
                ca = _as_bits(cache_all.to(torch.float32))
                for r in need[miss.numpy()][:4]:
                    pg = (r // STRIPE % n) * (d.max_rows // n) + (r // STRIPE // n) * STRIPE + r % STRIPE
                    row_bits = _as_bits(got[pg : pg + 1].to(torch.float32))
                    hit = (ca == row_bits).all(dim=1).nonzero().flatten().tolist()
                    logger.error(f"  chip {i} row {r} page {pg}: content equals cache pages {hit[:4]}")
            own = int((need // STRIPE % n == i).sum())
            logger.error(
                f"chip {i}: {int(miss.sum())} of {len(pages)} needed rows wrong ({int(zero)} still zero; {own} own), "
                f"e.g. rows {need[miss.numpy()][:5]}"
            )
    return bad


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "device_params, fabric",
    [(_fabric_params(f), f) for f in _FABRICS],
    ids=list(_FABRICS),
    indirect=["device_params"],
)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("kv_fmt", ["fp8", "bf16"])
@pytest.mark.parametrize("slabs, picks", [(4, 300), (8, 2048)], ids=["small", "dense_picks"])
def test_dispatch_exact(mesh_device, fabric, kv_fmt, slabs, picks):
    """Random top-k over three calls (program cache hits, persistent words back at zero): uniform, per-chip extents, empty."""
    n = mesh_device.get_num_devices()
    max_rows = slabs * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 2, max_rows, kv_fmt, seed=1)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    shard = ttnn.ShardTensorToMesh(mesh_device, dim=2)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rng = np.random.default_rng(3)
    # call 0: every chip picks over the whole cache; call 1: chip i's picks stop at a different point (its plan covers
    # fewer blocks, after a longer call left words in the inbox); call 2: nothing needed
    poison_host = torch.full((1, 1, max_rows, width), 3.0, dtype=torch.bfloat16)
    poison = ttnn.from_torch(
        poison_host,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        **common,
    )
    poison = poison if dtype == ttnn.bfloat16 else ttnn.typecast(poison, dtype)
    if not _FAST:
        poison_bits = _as_bits(
            ttnn.to_torch(
                ttnn.get_device_tensors(poison if dtype == ttnn.bfloat16 else ttnn.typecast(poison, ttnn.bfloat16))[0]
            )[0, 0].to(torch.float32)
        )
    for call, slot in ((0, 0), (1, 1), (2, 0)):
        ttnn.copy(poison, d.output)
        natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
        if call == 1:
            for i in range(n):
                natural[i] %= max(STRIPE, max_rows * (i + 1) // n)
        natural[:, :, picks:] = max_rows  # sentinel past the cache: ignored
        if call == 2:
            natural[:] = max_rows
        idx = ttnn.from_torch(
            torch.from_numpy(natural.reshape(1, 1, n * STRIPE, TOPK).astype(np.int32)),
            dtype=ttnn.uint32,
            mesh_mapper=shard,
            **common,
        )
        table = d.plan(idx, chunk_start=max_rows - n * STRIPE)
        d(cache, table, slot=slot)
        ttnn.synchronize_device(mesh_device)
        bad = _check(mesh_device, d, cache, slot, natural)
        assert bad == 0, f"call {call}: {bad} needed rows wrong"
        # nothing else changed: every page outside the chip's needed and relayed rows still holds the poison
        touched = _touched(tuple(mesh_device.shape), natural, max_rows, *_FABRICS[fabric][1:])
        if _FAST:
            sums = _row_sums(mesh_device, d.output, 0)[:, 0]
            psum = _row_sums(mesh_device, poison, 0)[0, 0, 0]
            for i in sorted({0, n // 2, n - 1}):
                keep = torch.ones(max_rows, dtype=torch.bool)
                keep[list(touched[i])] = False
                stray = int((sums[i][keep] != psum).any(dim=1).sum())
                assert stray == 0, f"call {call} chip {i}: {stray} pages written that no tree puts there"
            logger.info(f"call {call}: every needed row landed, nothing else written (checksums)")
            continue
        outs = ttnn.get_device_tensors(d.output if dtype == ttnn.bfloat16 else ttnn.typecast(d.output, ttnn.bfloat16))
        for i in sorted({0, n // 2, n - 1}):
            got = _as_bits(ttnn.to_torch(outs[i])[0, 0].to(torch.float32))
            keep = torch.ones(max_rows, dtype=torch.bool)
            keep[list(touched[i])] = False
            stray = int((got[keep] != poison_bits[keep]).any(dim=1).sum())
            assert stray == 0, f"call {call} chip {i}: {stray} pages written that no tree puts there"
        logger.info(f"call {call}: every needed row landed, nothing else written")


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "device_params, fabric",
    [(_fabric_params(f), f) for f in _FABRICS],
    ids=list(_FABRICS),
    indirect=["device_params"],
)
@pytest.mark.parametrize("mesh_device", [_MESH], indirect=True)
@pytest.mark.parametrize("split_slabs", [0, 3, 7], ids=["split0", "split_mid", "split_last"])
@pytest.mark.parametrize("replay", ["no_replay", "replay", "replay_model", "replay_fallback", "replay_stale"])
@pytest.mark.parametrize("slabs", [8, 4], ids=["slabs8", "slabs4"])
def test_dispatch_parts(mesh_device, fabric, split_slabs, replay, slabs):
    """part=PREFIX sends exactly the needed rows of blocks before the plan's split block, REST the others: each alone
    into a poisoned buffer (its rows exact, the other part's rows still poison), then PREFIX + REST == ALL.
    replay: the first call records the routing of every part's own rows, every later one replays it (replay_model: as
    GLM, on the top 3 rows, PREFIX a program per chip, REST one program; replay_fallback: replays from a record never
    written, so every chip routes; replay_stale: replays with another plan build's generation, so every chip routes).
    Each replaying call's recorders report replayed or routed."""
    if slabs != 8 and (replay != "replay" or split_slabs >= slabs):
        pytest.skip("slabs 4: the replay case at splits below 4")
    n = mesh_device.get_num_devices()
    max_rows = slabs * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=7)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rng = np.random.default_rng(11)
    natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
    natural[:, :, 1024:] = max_rows
    idx = ttnn.from_torch(
        torch.from_numpy(natural.reshape(1, 1, n * STRIPE, TOPK).astype(np.int32)),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
        **common,
    )
    chunk_start = split_slabs * n * STRIPE
    table = d.plan(idx, chunk_start=chunk_start)
    split_block = chunk_start // STRIPE
    poison = ttnn.from_torch(
        torch.full((1, 1, max_rows, width), 3.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        **common,
    )
    poison = poison if dtype == ttnn.bfloat16 else ttnn.typecast(poison, dtype)
    as_bf16 = lambda t: t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
    if not _FAST:
        cache_all = ttnn.to_torch(as_bf16(cache), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))[0, 0]
        cache_bits = _as_bits(cache_all.to(torch.float32))
        poison_bits = _as_bits(ttnn.to_torch(ttnn.get_device_tensors(as_bf16(poison))[0])[0, 0, :1].to(torch.float32))

    def page(g):
        return (g // STRIPE % n) * (max_rows // n) + (g // STRIPE // n) * STRIPE + g % STRIPE

    if _FAST:
        cache_sums = _row_sums(mesh_device, cache, 2)[0, 0]  # [rows, 2]
        poison_sum = _row_sums(mesh_device, poison, 0)[0, 0, 0]  # (every chip's poison row is the same)

    def check(sent, label):
        if _FAST:
            sums = _row_sums(mesh_device, d.output, 0)[:, 0]  # [chips, pages, 2]
            for i in range(n):
                need = np.unique(natural[i].ravel())
                need = need[(need >= 0) & (need < max_rows)]
                prefix = need // STRIPE < split_block
                for sel, name in ((prefix, "PREFIX"), (~prefix, "REST")):
                    if not sel.any():
                        continue
                    pg = torch.from_numpy(page(need[sel]).astype(np.int64))
                    got = sums[i][pg]
                    want = cache_sums[pg] if name in sent else poison_sum.expand_as(got)
                    bad = int((got != want).any(dim=1).sum())
                    what = "wrong" if name in sent else "written by mistake"
                    assert bad == 0, f"{label} chip {i}: {bad} {name} rows {what} (checksums)"
            return
        outs = ttnn.get_device_tensors(as_bf16(d.output))
        for i in range(n):
            need = np.unique(natural[i].ravel())
            need = need[(need >= 0) & (need < max_rows)]
            prefix = need // STRIPE < split_block
            got = _as_bits(ttnn.to_torch(outs[i])[0, 0].to(torch.float32))
            for sel, name in ((prefix, "PREFIX"), (~prefix, "REST")):
                pages = torch.from_numpy(page(need[sel]).astype(np.int64))
                if pages.numel() == 0:
                    continue
                exact = (got[pages] == cache_bits[pages]).all(dim=1)
                if name in sent:
                    assert bool(exact.all()), f"{label} chip {i}: {int((~exact).sum())} {name} rows wrong"
                else:
                    kept = (got[pages] == poison_bits).all(dim=1)  # (the other part's rows still poison)
                    assert bool(kept.all()), f"{label} chip {i}: {int((~kept).sum())} {name} rows written by mistake"

    blank = None
    if replay == "replay_fallback":  # a record never written (zeros: no magic)
        spec = ttnn.experimental.sparse_kv_dispatch_replay_spec(mesh_device, d.max_rows, STRIPE)
        blank = ttnn.zeros(
            spec.shape,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    # every call after the first reuses the plan's exchanged slices (skip_exchange)
    exchanged = False
    order = (("PREFIX",), ("REST",), ("PREFIX", "REST"), ("ALL",))
    for li, parts in enumerate(order):
        ttnn.copy(poison, d.output)
        for name in parts:
            kw = {}
            if replay in ("replay", "replay_model", "replay_stale"):
                kw = dict(replay=2 if exchanged else 1, replay_buffer=d.replay_buffer(), replay_generation=7)
            # (a record of plan build 7 replayed as build 8: PREFIX and REST first; their second calls, cache hits,
            # replay as 7: the generation is patched on a hit)
            stale = replay == "replay_stale" and exchanged and li < 2
            if stale:
                kw["replay_generation"] = 8
            if replay == "replay_model":  # (as GLM: the model's grid; REST one program, its own persistent words)
                rest = name == "REST"
                kw.update(
                    core_grid=_top_rows(mesh_device), single_program=rest, **(d.variant("single") if rest else {})
                )
            if replay == "replay_fallback" and exchanged:
                kw = dict(replay=2, replay_buffer=blank)
            d(cache, table, part={"ALL": 0, "PREFIX": 1, "REST": 2}[name], skip_exchange=exchanged, **kw)
            exchanged = True
            if kw.get("replay") == 2:  # each replaying call: every recorder of every chip 1 replayed (2: routed)
                got = _replay_status(kw["replay_buffer"])
                want = 2 if replay == "replay_fallback" or stale else 1
                assert got == {want}, f"{fabric} split {split_slabs} {replay} {name} of {'+'.join(parts)}: status {got}"
        ttnn.synchronize_device(mesh_device)
        sent = {"PREFIX", "REST"} if parts in (("ALL",), ("PREFIX", "REST")) else set(parts)
        check(sent, "+".join(parts))
        logger.info(f"{fabric} split {split_slabs} {replay}: {'+'.join(parts)} exact")


def _replay_status(buf):
    """The replay outcome each recorder of each chip wrote on its last replaying call (word 2 of its header line: 1
    replayed, 2 routed). A record's header counts its recorders (word 0, with the magic in word 3); a record never
    written (zeros) has only the lines the routing calls wrote."""
    out = set()
    for t in ttnn.get_device_tensors(buf):
        page0 = ttnn.to_torch(t)[0, 0, 0].to(torch.int64) & 0xFFFFFFFF
        recorders = int(page0[0]) if int(page0[3]) == 0x4B565054 else 63
        out |= {int(page0[16 * (1 + r) + 2]) for r in range(recorders)} - ({0} if recorders == 63 else set())
    return out


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    "device_params, fabric",
    [(_fabric_params(f), f) for f in _FABRICS],
    ids=list(_FABRICS),
    indirect=["device_params"],
)
@pytest.mark.parametrize("mesh_device", [_MESH], indirect=True)
@pytest.mark.parametrize("split_slabs", [3, 7], ids=["split_mid", "split_last"])
@pytest.mark.parametrize("sp_axis", [0, 1], ids=["sp0", "sp1"])
@pytest.mark.parametrize("replay", [False, True], ids=["no_replay", "replay"])
def test_dispatch_compact(mesh_device, fabric, split_slabs, sp_axis, replay):
    """Compact landing: the plan's rank table (rank_table=True) and the dispatch landing rows in the push's compact
    buffer. Every top-k index of every chip, rewritten by the plan (compact indices), addresses that row: ALL, and
    PREFIX then REST, each into a poisoned buffer."""
    n = mesh_device.get_num_devices()
    max_rows = 8 * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=13)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    rng = np.random.default_rng(17)
    natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
    natural[:, :, 1536:] = max_rows  # sentinel
    idx = ttnn.from_torch(
        torch.from_numpy(natural.reshape(1, 1, n * STRIPE, TOPK).astype(np.int32)),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
        **common,
    )
    chunk_start = split_slabs * n * STRIPE
    page_bytes = cache.buffer_aligned_page_size()
    table, compact_idx, rank = ttnn.experimental.sparse_push_plan(
        idx,
        stripe_chunk=STRIPE,
        max_rows=max_rows,
        page_bytes=page_bytes,
        chunk_start=chunk_start,
        owner_major=True,
        rank_table=True,
    )
    compact = ttnn.experimental.sparse_kv_push_create_output_buffer(
        mesh_device, distinct_rows=STRIPE * TOPK, max_rows=max_rows, stripe_chunk=STRIPE, row_width=width, dtype=dtype
    )
    rows = compact.shape[2]
    poison = ttnn.from_torch(
        torch.full((1, 1, rows, width), 3.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        **common,
    )
    poison = poison if dtype == ttnn.bfloat16 else ttnn.typecast(poison, dtype)
    as_bf16 = lambda t: t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
    if _FAST:
        cache_sums = _row_sums(mesh_device, cache, 2)[0, 0]
    else:
        cache_bits = _as_bits(
            ttnn.to_torch(as_bf16(cache), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))[0, 0].to(
                torch.float32
            )
        )
    pages_of = [ttnn.to_torch(t).reshape(STRIPE, TOPK).to(torch.int64) for t in ttnn.get_device_tensors(compact_idx)]

    def call(part, skip):
        return ttnn.experimental.sparse_kv_dispatch(
            cache,
            output_tensor=compact,
            table=table,
            inbox=d.inbox,
            stripe_chunk=STRIPE,
            max_rows=max_rows,
            fence_semaphore=d.sems[0],
            arrived_semaphore=d.sems[1],
            credit_semaphore=d.sems[2],
            inbox_semaphore=d.sems[3],
            num_links=d.links,
            part=part,
            skip_exchange=skip,
            rank_table=rank,
            sp_axis=sp_axis,
            **(dict(replay=2 if skip else 1, replay_buffer=d.replay_buffer()) if replay else {}),
        )

    rows_n, cols_n = tuple(mesh_device.shape)
    # owner o of block b (b % n) is on chip owner_chip(o): row-major o for sp_axis 0, (o % rows, o / rows) for 1
    owner_chip = lambda o: o if sp_axis == 0 else (o % rows_n) * cols_n + o // rows_n
    exchanged = False
    for parts in ((0,), (1, 2)):
        ttnn.copy(poison, compact)
        for part in parts:
            call(part, exchanged)
            if replay and exchanged:  # each replaying call: every planner of every chip replayed
                got = _replay_status(d.replay_buffer())
                assert got == {1}, f"{fabric} split {split_slabs} sp{sp_axis} part {part}: replay status {got}"
            exchanged = True
        ttnn.synchronize_device(mesh_device)
        if _FAST:
            sums = _row_sums(mesh_device, compact, 0)[:, 0]  # [chips, pages, 2]
            for i in range(n):
                nat = torch.from_numpy(natural[i]).to(torch.int64)
                valid = nat < max_rows
                pages, rws = pages_of[i][valid], nat[valid]
                owners = rws // STRIPE % n
                chips = owners if sp_axis == 0 else (owners % rows_n) * cols_n + owners // rows_n
                rws = chips * (max_rows // n) + (rws // STRIPE // n) * STRIPE + rws % STRIPE
                wrong = int((sums[i][pages] != cache_sums[rws]).any(dim=1).sum())
                assert wrong == 0, f"{fabric} parts {parts} chip {i}: {wrong} of {len(rws)} indices read a wrong row"
            logger.info(f"{fabric} split {split_slabs} parts {parts}: every compact index reads its row (checksums)")
            continue
        outs = ttnn.get_device_tensors(as_bf16(compact))
        for i in range(n):
            got = _as_bits(ttnn.to_torch(outs[i])[0, 0].to(torch.float32))
            nat = torch.from_numpy(natural[i]).to(torch.int64)
            valid = nat < max_rows
            pages, rws = pages_of[i][valid], nat[valid]
            # (the concatenated cache is in chip order: row g is on its owner's chip, at its local row)
            owners = rws // STRIPE % n
            chips = owners if sp_axis == 0 else (owners % rows_n) * cols_n + owners // rows_n
            rws = chips * (max_rows // n) + (rws // STRIPE // n) * STRIPE + rws % STRIPE
            wrong = int((got[pages] != cache_bits[rws]).any(dim=1).sum())
            if wrong and i == 0 and os.environ.get("KVD_DEBUG"):
                rt = ttnn.to_torch(ttnn.get_device_tensors(rank)[0])[0, 0].to(torch.int64)
                logger.error(f"rank page 0 (run bases): {rt[0, :n].tolist()}")
                bad = (got[pages] != cache_bits[rws]).any(dim=1).nonzero().flatten()[:6]
                poisoned = int((got == _as_bits(torch.full((1, got.shape[1]), 3.0))).all(dim=1).sum())
                logger.error(f"compact rows {got.shape[0]}, still poison {poisoned}")
                for j in bad.tolist():
                    r, pg = int(rws[j]), int(pages[j])
                    hit = (got == cache_bits[r]).all(dim=1).nonzero().flatten()[:4].tolist()
                    blk = r // STRIPE
                    logger.error(
                        f"row {r} (block {blk}, owner {blk % n}): plan page {pg}, row found at pages {hit}; rank page {rt[1 + blk, :12].tolist()}"
                    )
            assert wrong == 0, f"{fabric} parts {parts} chip {i}: {wrong} of {len(rws)} indices read a wrong row"
        logger.info(f"{fabric} split {split_slabs} parts {parts}: every compact index reads its row")


_GLM_TRACE = "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120/dsa"
_GLM_START = 1039360  # the trace's chunk start (a whole number of slabs)
# per-layer tree roofline (tools/roofline_real_topk_8x4.jsonl), us
_GLM_TREE_US = {6: 103, 14: 59, 30: 55, 46: 256, 62: 274, 74: 191}
# (42: the L42 512K dump, PREFIX, 8x4 tree roofline; 4x4: carve 519, stage 648-835 by its line axis)
_GLM_TREE_US[42] = 560


def _traced_us(mesh_device, fn, n=10):
    import time

    fn()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    us = (time.perf_counter() - t0) / n * 1e6
    ttnn.release_trace(mesh_device, tid)
    return us


@run_for_blackhole()
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [_TORUS_XY], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("layer", [int(x) for x in os.environ.get("KVD_LAYERS", "14,62").split(",")])
def test_dispatch_real_topk(mesh_device, layer):
    """Staged GLM-5.3 1M top-k: exact on two chips, and the traced time per call against the layer's tree roofline."""
    from safetensors.numpy import load_file

    f = f"{_GLM_TRACE}/dsa_topk_indices_layer_{layer}/rows_00000000_00005120.safetensors"
    if not os.path.exists(f):
        pytest.skip(f"not staged: {f}")
    n = mesh_device.get_num_devices()
    max_rows = _GLM_START + n * STRIPE
    natural = next(iter(load_file(f).values())).astype(np.int64).reshape(n, STRIPE, TOPK)
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=5)
    kw = {}
    if os.environ.get("KVD_B"):
        kw["rows_per_packet"] = int(os.environ["KVD_B"])
    d = Dispatch(mesh_device, max_rows, width, dtype)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    idx = ttnn.from_torch(
        torch.from_numpy(natural.reshape(1, 1, n * STRIPE, TOPK).astype(np.int32)),
        dtype=ttnn.uint32,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
        **common,
    )
    table = d.plan(idx, chunk_start=_GLM_START)
    d(cache, table, **kw)
    ttnn.synchronize_device(mesh_device)
    if not os.environ.get("KVD_SKIP_CHECK"):
        # exactness on two chips (a full 1M readback per chip is ~1.4 GB)
        as_bf16 = lambda t: t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
        cache_all = ttnn.to_torch(as_bf16(cache), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))[0, 0]
        outs = ttnn.get_device_tensors(as_bf16(d.output))
        for i in (0, n - 1):
            need = np.unique(natural[i].ravel())
            need = need[(need >= 0) & (need < max_rows)]
            pages = torch.from_numpy(
                ((need // STRIPE % n) * (max_rows // n) + (need // STRIPE // n) * STRIPE + need % STRIPE).astype(
                    np.int64
                )
            )
            got = ttnn.to_torch(outs[i])[0, 0]
            bad = int(
                (
                    (_as_bits(got[pages].to(torch.float32)) != _as_bits(cache_all[pages].to(torch.float32))).any(dim=1)
                ).sum()
            )
            assert bad == 0, f"layer {layer} chip {i}: {bad} of {len(pages)} needed rows wrong"
        logger.info(f"layer {layer}: chips 0 and n - 1 exact")
    if os.environ.get("KVD_PROFILE"):
        for _ in range(3):
            d(cache, table, **kw)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        return
    us = _traced_us(mesh_device, lambda: d(cache, table, **kw))
    roof = _GLM_TREE_US.get(layer)
    vs = f"tree roofline {roof} us, x{us / roof:.2f}" if roof else "no roofline staged"
    logger.warning(f"KVD layer {layer} 1M: {us:.0f} us per call ({vs}); HBAG measured ~4250 us")


@run_for_blackhole()
@pytest.mark.timeout(0)
@pytest.mark.parametrize("device_params", [_TORUS_XY], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_dispatch_ablate(mesh_device):
    """Ablations on real GLM top-k in one bring-up. Default case: the gates' heaviest, L42 at a 512K cache
    (KVD_TOPK_PT, a model dump: indices + chunk_start), the PREFIX part (the full layer's pre-send) landing in the
    compact buffer (rank table), as the model. KVD_LAYERS picks the staged 1M trace's layers instead (ALL, dense
    output: label such numbers as dense). KVD_ABLATE is a JSON list of configs, each {"name": ..., "env": {...},
    "kw": {...}, "grid_rows": [first, last], "replay": false, "check": false}. Every config clears the program cache
    (kernel edits recompile) and is timed traced."""
    import json

    from safetensors.numpy import load_file

    configs = json.loads(os.environ.get("KVD_ABLATE", '[{"name": "default"}]'))
    n = mesh_device.get_num_devices()
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    data = {}
    if os.environ.get("KVD_LAYERS"):  # the staged 1M trace (dense output)
        layers = [int(x) for x in os.environ["KVD_LAYERS"].split(",")]
        start, part, compact = _GLM_START, 0, False
        for layer in layers:
            f = f"{_GLM_TRACE}/dsa_topk_indices_layer_{layer}/rows_00000000_00005120.safetensors"
            if not os.path.exists(f):
                pytest.skip(f"not staged: {f}")
            data[layer] = next(iter(load_file(f).values())).astype(np.int64).reshape(n, STRIPE, TOPK)
    else:  # the model's L42 512K dump
        f = os.environ.get("KVD_TOPK_PT", "/data/pjosipovic/kvd_topk/topk_L42_c512000.pt")
        if not os.path.exists(f):
            pytest.skip(f"not staged: {f}")
        dump = torch.load(f)
        start, part, compact = int(dump["chunk_start"]), int(os.environ.get("KVD_PART", "1")), True
        layers = [42]
        data[42] = dump["indices"].reshape(n, STRIPE, -1).numpy().astype(np.int64)
    max_rows = start + n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=5)
    for layer in layers:
        natural = data[layer]
        data[layer] = (
            natural,
            ttnn.from_torch(
                torch.from_numpy(natural.reshape(1, 1, n * STRIPE, natural.shape[-1]).astype(np.int32)),
                dtype=ttnn.uint32,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
                **common,
            ),
        )
    as_bf16 = lambda t: t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)
    cache_all = None
    d = Dispatch(mesh_device, max_rows, width, dtype)
    rows = []
    for cfg in configs:
        saved = {k: os.environ.get(k) for k in cfg.get("env", {})}
        os.environ.update({k: str(v) for k, v in cfg.get("env", {}).items()})
        try:
            mesh_device.disable_and_clear_program_cache()
            mesh_device.enable_program_cache()
            kw = dict(cfg.get("kw", {}))
            if "grid_rows" in cfg:  # [first, last] rows, every column: e.g. the top rows by the Ethernet cores
                g = mesh_device.compute_with_storage_grid_size()
                r0, r1 = cfg["grid_rows"]
                kw["core_grid"] = ttnn.CoreRangeSet(
                    [ttnn.CoreRange(ttnn.CoreCoord(0, r0), ttnn.CoreCoord(g.x - 1, min(r1, g.y - 1)))]
                )
                logger.warning(f"KVDA {cfg.get('name')}: grid {g.x}x{g.y}, cores {kw['core_grid'].num_cores()}")
            if "grid_cols" in cfg:  # [first, last] columns, every row: e.g. the columns beside GLM's attention
                g = mesh_device.compute_with_storage_grid_size()
                c0, c1 = cfg["grid_cols"]
                kw["core_grid"] = ttnn.CoreRangeSet(
                    [ttnn.CoreRange(ttnn.CoreCoord(c0, 0), ttnn.CoreCoord(min(c1, g.x - 1), g.y - 1))]
                )
                logger.warning(f"KVDA {cfg.get('name')}: grid {g.x}x{g.y}, cores {kw['core_grid'].num_cores()}")
            for layer in layers:
                natural, idx = data[layer]
                kw = dict(kw, part=part)
                if compact:  # the model's landing: the compact buffer at the plan's rank table
                    table, _, rank = ttnn.experimental.sparse_push_plan(
                        idx,
                        stripe_chunk=STRIPE,
                        max_rows=max_rows,
                        page_bytes=cache.buffer_aligned_page_size(),
                        chunk_start=start,
                        owner_major=True,
                        rank_table=True,
                    )
                    if not hasattr(d, "compact"):
                        d.compact = ttnn.experimental.sparse_kv_push_create_output_buffer(
                            mesh_device,
                            distinct_rows=STRIPE * natural.shape[-1],
                            max_rows=max_rows,
                            stripe_chunk=STRIPE,
                            row_width=width,
                            dtype=dtype,
                        )
                    kw = dict(kw, rank_table=rank, output_tensor=d.compact)
                else:
                    table = d.plan(idx, chunk_start=start)
                kw_call = kw
                if cfg.get("record"):  # every call routes and records (the model's first call on a plan build)
                    kw_call = dict(kw, replay=1, replay_buffer=d.replay_buffer(), replay_generation=900 + len(rows))
                if cfg.get("replay"):  # record once on this plan build; the checked and timed calls replay
                    gen = 1000 + len(rows)
                    rec = dict(replay_buffer=d.replay_buffer(), replay_generation=gen)
                    d(cache, table, **kw, replay=1, **rec)
                    ttnn.synchronize_device(mesh_device)
                    kw_call = dict(kw, replay=2, skip_exchange=True, **rec)
                if cfg.get("check") and compact:
                    pytest.skip("check: dense output only (KVD_LAYERS)")
                if cfg.get("check"):  # poison first: an earlier config's rows must not pass for this one's
                    zeros = ttnn.zeros(d.output.shape, dtype=ttnn.bfloat16, **common)
                    poison = zeros if d.output.dtype == ttnn.bfloat16 else ttnn.typecast(zeros, d.output.dtype)
                    ttnn.copy(poison, d.output)
                    ttnn.deallocate(poison)
                d(cache, table, **kw_call)
                ttnn.synchronize_device(mesh_device)
                exact = None
                if cfg.get("check"):
                    if cache_all is None:
                        cache_all = ttnn.to_torch(
                            as_bf16(cache), mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2)
                        )[0, 0]
                    outs = ttnn.get_device_tensors(as_bf16(d.output))
                    bad = 0
                    for i in (0, n - 1):
                        need = np.unique(natural[i].ravel())
                        need = need[(need >= 0) & (need < max_rows)]
                        pages = torch.from_numpy(
                            (need // STRIPE % n) * (max_rows // n) + (need // STRIPE // n) * STRIPE + need % STRIPE
                        )
                        got = ttnn.to_torch(outs[i])[0, 0]
                        bad += int(
                            (_as_bits(got[pages].to(torch.float32)) != _as_bits(cache_all[pages].to(torch.float32)))
                            .any(dim=1)
                            .sum()
                        )
                    exact = bad == 0
                    assert exact, f"{cfg.get('name')} L{layer}: {bad} needed rows wrong on chips 0 and n - 1"
                us = _traced_us(mesh_device, lambda: d(cache, table, **kw_call))
                plan_us = _traced_us(mesh_device, lambda: d.plan(idx, chunk_start=start)) if cfg.get("plan") else None
                rows.append((cfg.get("name"), layer, us, plan_us, exact))
                logger.warning(
                    f"KVDA {cfg.get('name')} L{layer}: {us:.0f} us"
                    + (f" plan {plan_us:.0f} us" if plan_us else "")
                    + (f" exact={exact}" if exact is not None else "")
                )
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    for name, layer, us, plan_us, exact in rows:
        roof = _GLM_TREE_US.get(layer)
        logger.warning(
            f"KVDA | {name:24s} | L{layer} | {us:7.0f} us | x{us / roof:5.2f} roofline"
            + (f" | plan {plan_us:.0f} us" if plan_us else "")
            + (f" | exact={exact}" if exact is not None else "")
        )


# Tiers (KVD_TIER=smoke|full): the cases of one fabric in one mesh open, cheapest first. smoke: the model's paths
# (PREFIX routed + record, REST replayed as one program on the model grid, compact landing with replay) and one
# fabric with a line axis; full: every exact / parts / compact case on torus XY and the model paths on the others.
_SMOKE = {
    "torus_xy": [
        ("test_dispatch_parts", dict(split_slabs=3, replay="replay_model", slabs=8)),
        ("test_dispatch_compact", dict(split_slabs=3, sp_axis=0, replay=True)),
    ],
    "torus_x": [("test_dispatch_parts", dict(split_slabs=3, replay="replay_model", slabs=8))],
}
_FULL = {
    "torus_xy": [
        ("test_dispatch_exact", dict(kv_fmt=f, slabs=s, picks=p))
        for f in ("fp8", "bf16")
        for s, p in ((4, 300), (8, 2048))
    ]
    + [
        ("test_dispatch_parts", dict(split_slabs=sp, replay=r, slabs=8))
        for sp in (0, 3, 7)
        for r in ("no_replay", "replay", "replay_model", "replay_fallback", "replay_stale")
    ]
    + [("test_dispatch_parts", dict(split_slabs=sp, replay="replay", slabs=4)) for sp in (0, 3)]
    + [
        ("test_dispatch_compact", dict(split_slabs=sp, sp_axis=a, replay=r))
        for sp in (3, 7)
        for a in (0, 1)
        for r in (False, True)
    ],
    **{
        f: [("test_dispatch_parts", dict(split_slabs=3, replay=r, slabs=8)) for r in ("no_replay", "replay_model")]
        + [("test_dispatch_compact", dict(split_slabs=3, sp_axis=0, replay=True))]
        for f in ("torus_x", "torus_y", "mesh_2d")
    },
}


def tier_cases(tier, fabric):
    return (_SMOKE if tier == "smoke" else _FULL).get(fabric, [])


_KVD_KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels"
_MIN_STACK_HEADROOM = 256


def _trisc_stack_headroom():
    """Per kvd3 TRISC ELF built from the current kernel sources: local memory left for the stack, i.e. the firmware's
    __stack_top - the kernel's local data end - (the firmware's frames + every frame in the kernel ELF, an upper bound).
    The TRISC's local memory is 4 KB and an overflow corrupts the kernel's state silently (a hang, not an error)."""
    import glob
    import re
    import subprocess

    home = os.environ.get("TT_METAL_HOME", os.getcwd())
    tools = os.path.join(home, "runtime/sfpi/compiler/riscv-tt-elf/bin")
    cache = os.environ.get("TT_METAL_CACHE", os.path.expanduser("~/.cache"))
    srcs = glob.glob(os.path.join(home, _KVD_KERNEL_DIR, "*"))
    if not srcs or not os.path.isdir(tools):
        return []
    newest_src = max(os.path.getmtime(f) for f in srcs)

    def run(tool, *args):
        return subprocess.run([os.path.join(tools, tool), *args], capture_output=True, text=True).stdout

    def frames(elf):
        return sum(int(m) for m in re.findall(r"addi\s+sp,sp,-(\d+)", run("objdump", "-d", elf)))

    out, fw = [], {}
    for elf in glob.glob(os.path.join(cache, "tt-metal-cache*/kernels/kvd3_*trisc/*/trisc*/trisc*.elf")):
        if os.path.getmtime(elf) < newest_src:
            continue  # (built from older sources)
        risc = os.path.basename(elf)[:-4]
        fw_elf = os.path.join(elf.split("/kernels/")[0], "firmware", risc, risc + ".elf")
        if fw_elf not in fw:
            top = re.search(r"([0-9a-f]+) \w __stack_top", run("nm", fw_elf))
            fw[fw_elf] = (int(top.group(1), 16), frames(fw_elf)) if top else None
        if fw[fw_elf] is None:
            continue
        top, fw_frames = fw[fw_elf]
        end = 0
        for line in run("readelf", "-lW", elf).splitlines():
            f = line.split()
            if f and f[0] == "LOAD" and f[2].startswith("0xffb"):
                end = max(end, int(f[2], 16) + int(f[5], 16))
        if end:
            out.append((top - end - fw_frames - frames(elf), elf))
    return out


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize(
    "device_params, fabric",
    [(_fabric_params(f), f) for f in _FABRICS],
    ids=list(_FABRICS),
    indirect=["device_params"],
)
@pytest.mark.parametrize("mesh_device", [_MESH], indirect=True)
def test_dispatch_tier(mesh_device, fabric):
    """KVD_TIER=smoke|full: the tier's cases for this fabric in one mesh open (checksum compares, KVD_FAST_CHECK)."""
    import time

    tier = os.environ.get("KVD_TIER", "smoke")
    cases = tier_cases(tier, fabric)
    if not cases:
        pytest.skip(f"no {tier} cases on {fabric}")
    failed = []
    for name, params in cases:
        t0 = time.time()
        try:
            globals()[name](mesh_device, fabric, **params)
            status = "PASS"
        except pytest.skip.Exception:
            status = "SKIP"
        except AssertionError as e:
            status = f"FAIL {e}"
            failed.append(f"{name} {params}: {e}")
        logger.warning(f"KVDTIER {tier} {fabric} {status[:4]} {time.time() - t0:5.1f} s {name} {params}")
    low = [f"{h} B {e}" for h, e in _trisc_stack_headroom() if h < _MIN_STACK_HEADROOM]
    assert not low, f"kvd3 TRISC stack headroom under {_MIN_STACK_HEADROOM} B: " + "; ".join(low)
    assert not failed, "; ".join(failed)

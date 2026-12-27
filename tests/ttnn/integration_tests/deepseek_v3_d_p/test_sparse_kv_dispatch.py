# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_kv_dispatch: the KV rows every chip's top-k needs, sent over store-and-forward trees into each chip's
compact buffer, at the pages sparse_kv_plan's compact indices address.

Checked by two checksums a row: on every chip, every valid top-k entry's compact page matches the cache row the entry
names, and every page no wanted row lands at still matches the poison the buffer was filled with (relay chips only
forward rows)."""

import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import (
    KVPE_FORMATS,
    glm_1m_topk,
    seeded_kvpe_cache,
)
from models.common.ci_failure import assert_perf_gate
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from tt_py_test_utils_common.measure.determinism import check_determinism
from tt_py_test_utils_common.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import detect_num_devices
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import dispatch_grids
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from tests.ttnn.unit_tests.operations.high_power import require_high_power

# A chip's query rows of a GLM-5.3 5120-token chunk, which is also the cache's block (stripe chunk): 160 on the Galaxy
# (the 4x4 carve too: its stage runs 2560-token chunks), 640 on a LoudBox, 1280 on a QuietBox.
TOPK, STRIPE = 2048, {8: 640, 4: 1280}.get(detect_num_devices(), 160)
_WORD_SPLIT_BLOCK = 4  # plan table slot header: the block holding the chunk start (sparse_kv_plan_constants.hpp)
GLM_QUERY_ROWS = STRIPE

# the GLM-5.3 mesh's fabric (its production packet payload)
_TORUS_XY = {
    "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
    "l1_small_size": 2048,
    "trace_region_size": 64 * 1024 * 1024,
    # (GLM-5.3's MoE is the MoE block: the payload the runner opens with, moe_impl.moe_block_fabric_payload_size)
    "fabric_router_config": create_fabric_router_config(
        max_payload_size=moe_block_fabric_payload_size(GLM53Config, GLM53Config.FABRIC_PAYLOAD_SIZE)
    ),
}

# every 2D fabric the dispatch supports
_FABRICS = {
    "torus_xy": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    "torus_x": ttnn.FabricConfig.FABRIC_2D_TORUS_X,
    "torus_y": ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
    "mesh_2d": ttnn.FabricConfig.FABRIC_2D,
}

# The whole Galaxy, the 4x4 carve (run_subtorus_4x4_tests.sh narrows the Galaxy to it and selects the xy4 rows), a
# LoudBox or a QuietBox; each skips on the others.
_MESHES = pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param((8, 4), id="8x4"),
        pytest.param((4, 4), id="xy4"),
        pytest.param((2, 4), id="2x4"),
        pytest.param((4, 2), id="4x2"),
        pytest.param((2, 2), id="2x2"),
    ],
    indirect=True,
)
# The mesh of the box's every chip, on the 2D fabric every box has, for the tests that run once a box.
_BOX_MESH = {32: (8, 4), 8: (2, 4), 4: (2, 2)}.get(detect_num_devices(), (8, 4))
_BOX_FABRIC = {**_TORUS_XY, "fabric_config": ttnn.FabricConfig.FABRIC_2D}


def _fabric_params(name):
    return {**_TORUS_XY, "fabric_config": _FABRICS[name], "require_exact_physical_num_devices": True}


_FABRIC_PARAMS = pytest.mark.parametrize(
    "device_params, fabric",
    [(_fabric_params(f), f) for f in _FABRICS],
    ids=list(_FABRICS),
    indirect=["device_params"],
)


def _grid(mesh_device):
    g = mesh_device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


def _semaphores(mesh_device):
    return [
        ttnn.create_global_semaphore(mesh_device, _grid(mesh_device), 0, ttnn.BufferType.L1_SMALL) for _ in range(4)
    ]


class Plan:
    """One sparse_kv_plan build: the table the dispatch exchanges, the rank table it lands rows by, and the indices
    rewritten to compact pages."""

    def __init__(self, indices, max_rows, chunk_start=None, chunk_start_tensor=None, *, compact_offset=0):
        self.table, self.pages, self.rank = ttnn.experimental.sparse_kv_plan(
            indices,
            stripe_chunk=STRIPE,
            max_rows=max_rows,
            chunk_start=chunk_start,
            chunk_start_tensor=chunk_start_tensor,
            compact_offset=compact_offset,
        )


class Dispatch:
    """Owns the dispatch's compact buffer, inbox and semaphores for one mesh, cache size and row format."""

    def __init__(self, mesh_device, max_rows, width, dtype, links=2):
        self.mesh_device, self.max_rows, self.links = mesh_device, max_rows, links
        n = mesh_device.get_num_devices()
        self.output = ttnn.experimental.sparse_kv_dispatch_create_output_buffer(
            mesh_device,
            distinct_rows=STRIPE * TOPK,
            max_rows=max_rows,
            stripe_chunk=STRIPE,
            row_width=width,
            dtype=dtype,
        )
        slot_words = ttnn.experimental.sparse_kv_dispatch_inbox_slot_bytes(max_rows, STRIPE, n) // 4
        # the inbox (every chip's plan slice for this owner) in L1, interleaved: the planners read ~32 x 64 B lines a
        # word from it
        self.inbox = ttnn.from_torch(
            torch.zeros(1, 1, n, slot_words, dtype=torch.int32),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        self.sems = _semaphores(mesh_device)
        ttnn.synchronize_device(mesh_device)

    def plan(self, indices, chunk_start):
        return Plan(indices, self.max_rows, chunk_start)

    def variant(self, tag):
        """The persistent words of another program variant (another grid or placement: one set a variant, as the
        model's dispatch_semaphores)."""
        if not hasattr(self, "_variants"):
            self._variants = {}
        if tag not in self._variants:
            sems = _semaphores(self.mesh_device)
            self._variants[tag] = dict(
                fence_semaphore=sems[0], arrived_semaphore=sems[1], barrier_semaphore=sems[2], inbox_semaphore=sems[3]
            )
        return self._variants[tag]

    def replay_buffer(self):
        if not hasattr(self, "_replay"):
            spec = ttnn.experimental.sparse_kv_dispatch_replay_spec(self.mesh_device, self.max_rows, STRIPE)
            self._replay = ttnn.allocate_tensor_on_device(spec, self.mesh_device)
        return self._replay

    def __call__(self, cache, plan, slot=0, **kw):
        args = dict(
            output_tensor=self.output,
            table=plan.table,
            rank_table=plan.rank,
            inbox=self.inbox,
            stripe_chunk=STRIPE,
            max_rows=self.max_rows,
            fence_semaphore=self.sems[0],
            arrived_semaphore=self.sems[1],
            barrier_semaphore=self.sems[2],
            inbox_semaphore=self.sems[3],
            num_links=self.links,
            batch_index=slot,
        )
        args.update(kw)
        return ttnn.experimental.sparse_kv_dispatch(cache, **args)


def _top_rows(mesh_device):
    """The model's dispatch grid (sparse_kv_dispatch.dispatch_grids for GLM-5.3's query rows a chip)."""
    return dispatch_grids(mesh_device.compute_with_storage_grid_size(), GLM_QUERY_ROWS)[1]


def _cache(mesh_device, slots, rows, kv_fmt, seed):
    """(cache sharded over the chips by row, row width, dtype)."""
    cache = seeded_kvpe_cache(mesh_device, slots, rows, kv_fmt, ttnn.ShardTensorToMesh(mesh_device, dim=2), seed)
    return (cache, *KVPE_FORMATS[kv_fmt])


def _indices(mesh_device, natural):
    n = mesh_device.get_num_devices()
    return ttnn.from_torch(
        torch.from_numpy(natural.reshape(1, 1, n * STRIPE, TOPK).astype(np.int32)),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )


def _poison(mesh_device, like):
    """A replicated buffer of `like`'s shape and type, every element 3.0."""
    host = torch.full(tuple(like.shape), 3.0, dtype=torch.bfloat16)
    p = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return p if like.dtype == ttnn.bfloat16 else ttnn.typecast(p, like.dtype)


# Rows are compared by per-row checksums computed on device (each row's sum and its column-weighted sum, the same device
# arithmetic on both sides, so identical rows give identical checksums) instead of reading every chip's whole buffer
# back.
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
    tw = ttnn.multiply(tl, w)
    s2 = ttnn.sum(tw, dim=3, keepdim=True)
    comp = ttnn.ConcatMeshToTensor(mesh_device, dim=concat_dim)
    h = torch.cat(
        [ttnn.to_torch(x, mesh_composer=comp)[..., :1].to(torch.float32) for x in (s1, s2)], dim=-1
    )  # [.., rows, 2]
    for x in (tw, s1, s2) + ((tl,) if tl is not b else ()) + ((b,) if b is not t else ()):
        ttnn.deallocate(x)
    return h


def _landing(mesh_device, plan, natural, max_rows, sp_axis=0):
    """Per chip, its valid top-k entries as (compact pages, rows of the concatenated cache, global rows). The cache is
    sharded in chip order: global row g is on its owner's chip, owner o = (g / stripe) % n on the chip at o's position
    (row-major for sp_axis 0; (o % rows, o / rows) for 1)."""
    R, C = tuple(mesh_device.shape)
    n = R * C
    out = []
    for i, t in enumerate(ttnn.get_device_tensors(plan.pages)):
        pages = ttnn.to_torch(t).reshape(-1).to(torch.int64) & 0xFFFFFFFF
        g = torch.from_numpy(natural[i].reshape(-1)).to(torch.int64)
        valid = (g >= 0) & (g < max_rows)
        pages, g = pages[valid], g[valid]
        owners = g // STRIPE % n
        chips = owners if sp_axis == 0 else (owners % R) * C + owners // R
        out.append((pages, chips * (max_rows // n) + (g // STRIPE // n) * STRIPE + g % STRIPE, g))
    return out


def _verify(mesh_device, out, cache_sig, landing, *, poison_row=None, want=None, label=""):
    """Every entry `want` selects (all by default; want maps global rows to a mask) matches its cache row's checksums at
    its compact page; with poison_row, every other page still matches the poison's."""
    sig = _row_sums(mesh_device, out, 0)[:, 0]  # [chips, pages, k]
    for i, (pages, rows, g) in enumerate(landing):
        sel = want(g) if want is not None else torch.ones_like(g, dtype=torch.bool)
        bad = int((sig[i][pages[sel]] != cache_sig[rows[sel]]).any(dim=1).sum())
        assert bad == 0, f"{label} chip {i}: {bad} of {int(sel.sum())} entries read a wrong row"
        if poison_row is not None:
            keep = torch.ones(sig.shape[1], dtype=torch.bool)
            keep[pages[sel]] = False
            stray = int((sig[i][keep] != poison_row).any(dim=1).sum())
            assert stray == 0, f"{label} chip {i}: {stray} pages written that no wanted row lands at"


def _case_exact(mesh_device, fabric, kv_fmt, slabs, picks):
    """Random top-k over three calls (program cache hits, persistent words back at zero): uniform, per-chip extents,
    empty."""
    n = mesh_device.get_num_devices()
    max_rows = slabs * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 2, max_rows, kv_fmt, seed=1)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    poison = _poison(mesh_device, d.output)
    poison_row = _row_sums(mesh_device, poison, 0)[0, 0, 0]
    rng = np.random.default_rng(3)
    # call 0: every chip picks over the whole cache; call 1: chip i's picks stop at a different point (its plan covers
    # fewer blocks, after a longer call left words in the inbox); call 2: nothing needed
    for call, slot in ((0, 0), (1, 1), (2, 0)):
        ttnn.copy(poison, d.output)
        natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
        if call == 1:
            for i in range(n):
                natural[i] %= max(STRIPE, max_rows * (i + 1) // n)
        natural[:, :, picks:] = max_rows  # sentinel past the cache: ignored
        if call == 2:
            natural[:] = max_rows
        plan = d.plan(_indices(mesh_device, natural), chunk_start=max_rows - n * STRIPE)
        d(cache, plan, slot=slot)
        ttnn.synchronize_device(mesh_device)
        _verify(
            mesh_device,
            d.output,
            _row_sums(mesh_device, cache, 2)[slot, 0],
            _landing(mesh_device, plan, natural, max_rows),
            poison_row=poison_row,
            label=f"{fabric} call {call}",
        )
        logger.info(f"{fabric} call {call}: every entry reads its row, nothing else written")


def _case_vk(mesh_device, fabric):
    """Check both packet sizes and landing pitches in one program cache, including local copies and partial packets."""
    n = mesh_device.get_num_devices()
    maximum = 4 * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 2, maximum, "fp8", seed=54)
    assert width == 656 and dtype == ttnn.fp8_e4m3
    dispatch = Dispatch(mesh_device, maximum, width, dtype)
    prefix = ttnn.empty(
        (1, 1, dispatch.output.shape[2], 528), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device
    )

    def read(tensor):
        raw = ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        return raw.contiguous().view(torch.uint8).reshape(n, -1, tensor.shape[2], tensor.shape[-1]).clone()

    initial = read(cache)
    reference = initial.transpose(0, 1).reshape(2, maximum, width)
    rng = np.random.default_rng(54)
    picks = np.full((n, STRIPE, TOPK), maximum, dtype=np.int64)
    for chip in range(n):
        valid = 1 + 5 * chip
        picks[chip, :, :valid] = rng.integers(0, maximum, size=(STRIPE, valid))
    # Fill the final destination to the exact limit, leaving sparse writes elsewhere.
    picks[-1].fill(maximum)
    picks[-1, :, : maximum // STRIPE] = rng.permutation(maximum).reshape(STRIPE, -1)
    plan = dispatch.plan(_indices(mesh_device, picks), chunk_start=maximum - n * STRIPE)
    landing = _landing(mesh_device, plan, picks, maximum)
    assert all(pages.numel() == (1 + 5 * chip) * STRIPE for chip, (pages, _, _) in enumerate(landing[:-1]))
    assert torch.equal(landing[-1][0].sort().values, torch.arange(maximum))
    for output, slot in ((dispatch.output, 1), (prefix, 0), (dispatch.output, 0), (prefix, 1)):
        live = output.shape[-1]
        poison = _poison(mesh_device, output)
        untouched = read(poison).squeeze(1)
        ttnn.copy(poison, output)
        dispatch(cache, plan, slot=slot, output_tensor=output)
        actual = read(output).squeeze(1)
        for chip, (pages, rows, _) in enumerate(landing):
            assert torch.equal(actual[chip, pages], reference[slot, rows, :live]), (chip, slot, live)
            other = torch.ones(actual.shape[1], dtype=torch.bool)
            other[pages] = False
            assert torch.equal(actual[chip, other], untouched[chip, other]), (chip, slot, live)
    assert torch.equal(read(cache), initial)


def _case_parts(mesh_device, fabric, split_slabs, replay, slabs, sp_axis):
    """part=PREFIX sends exactly the needed rows of blocks before the plan's split block, REST the others: each alone
    into a poisoned buffer (its rows exact, every other page still poison), then PREFIX + REST == ALL.
    replay: the first call records the routing of every part's own rows, every later one replays it (replay_model: as
    GLM, on the top 3 rows, PREFIX minimizes hops, REST packs TX cores; replay_fallback: replays from a record never
    written, so every chip routes; replay_stale: replays with another plan build's generation, so every chip routes).
    Each replaying call's recorders report replayed or routed. sp_axis 1: the cache's blocks stripe along mesh axis 1
    first, so a block's owner index is not its chip's row-major rank."""
    n = mesh_device.get_num_devices()
    max_rows = slabs * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=7)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    rng = np.random.default_rng(11)
    natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
    natural[:, :, 1024:] = max_rows
    chunk_start = split_slabs * n * STRIPE
    plan = d.plan(_indices(mesh_device, natural), chunk_start=chunk_start)
    split_block = chunk_start // STRIPE
    poison = _poison(mesh_device, d.output)
    poison_row = _row_sums(mesh_device, poison, 0)[0, 0, 0]
    cache_sig = _row_sums(mesh_device, cache, 2)[0, 0]
    landing = _landing(mesh_device, plan, natural, max_rows, sp_axis)
    wants = {
        ("PREFIX",): lambda g: g // STRIPE < split_block,
        ("REST",): lambda g: g // STRIPE >= split_block,
    }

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
    for li, parts in enumerate((("PREFIX",), ("REST",), ("PREFIX", "REST"), ("ALL",))):
        ttnn.copy(poison, d.output)
        for name in parts:
            kw = dict(sp_axis=sp_axis)
            if replay in ("replay", "replay_model", "replay_stale"):
                kw.update(replay=2 if exchanged else 1, replay_buffer=d.replay_buffer(), replay_generation=7)
            # (replay_stale: PREFIX records plan build 7, the first REST replays it as build 8, so every chip routes;
            # the later calls, cache hits, replay as 7: the generation is patched on a hit)
            stale = replay == "replay_stale" and exchanged and li < 2
            if stale:
                kw["replay_generation"] = 8
            if replay == "replay_model":
                kw["core_grid"] = _top_rows(mesh_device)
            if name == "REST":
                kw.update(d.variant("packed"))
            if replay == "replay_fallback" and exchanged:
                kw.update(replay=2, replay_buffer=blank)
            d(cache, plan, part={"ALL": 0, "PREFIX": 1, "REST": 2}[name], skip_exchange=exchanged, **kw)
            exchanged = True
            if kw.get("replay") == 2:  # each replaying call: every recorder of every chip 1 replayed (2: routed)
                got = _replay_status(kw["replay_buffer"])
                want = 2 if replay == "replay_fallback" or stale else 1
                assert all(
                    chip == {want} for chip in got
                ), f"{fabric} split {split_slabs} {replay} {name} of {'+'.join(parts)}: status per chip {got}"
        ttnn.synchronize_device(mesh_device)
        label = f"{fabric} sp{sp_axis} split {split_slabs} {replay} {'+'.join(parts)}"
        _verify(mesh_device, d.output, cache_sig, landing, poison_row=poison_row, want=wants.get(parts), label=label)
        logger.info(f"{label}: rows match")


def _case_traced(mesh_device, fabric):
    """Captured once as the model runs it (the plan reading the chunk start from a tensor, PREFIX recording on the
    model's grid, REST replayed with packed ports, the cache slot read from a tensor), then replayed for three chunks
    whose top-k, chunk start and cache slot change in place: every replay lands every row, nothing else."""
    n = mesh_device.get_num_devices()
    max_rows = 8 * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 3, max_rows, "fp8", seed=29)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    common = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    scalar = lambda v: ttnn.from_torch(
        torch.tensor([[[[v]]]], dtype=torch.int32), dtype=ttnn.uint32, mesh_mapper=replicate, **common
    )
    rng = np.random.default_rng(31)

    def chunk(k):  # (top-k, chunk start, cache slot) of chunk k
        natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
        natural[:, :, 1024:] = max_rows
        return natural, (2 + 2 * k) * n * STRIPE, k % 3

    natural, start, slot = chunk(0)
    idx, start_t, slot_t = _indices(mesh_device, natural), scalar(start), scalar(slot)
    rec = dict(replay_buffer=d.replay_buffer(), replay_generation=3, batch_index_tensor=slot_t)
    grid = dict(core_grid=_top_rows(mesh_device))
    rest = d.variant("packed")

    def step():
        plan = Plan(idx, max_rows, chunk_start_tensor=start_t)
        d(cache, plan, part=1, replay=1, **rec, **grid)
        d(cache, plan, part=2, replay=2, skip_exchange=True, **rec, **grid, **rest)
        return plan

    step()  # (compiles every program outside the capture)
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    plan = step()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    poison = _poison(mesh_device, d.output)
    poison_row = _row_sums(mesh_device, poison, 0)[0, 0, 0]
    cache_sig = _row_sums(mesh_device, cache, 2)
    try:
        for k in range(3):
            if k:
                natural, start, slot = chunk(k)
                for src, dst in (
                    (_indices(mesh_device, natural), idx),
                    (scalar(start), start_t),
                    (scalar(slot), slot_t),
                ):
                    ttnn.copy(src, dst)
                    ttnn.deallocate(src)
            ttnn.copy(poison, d.output)
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            # the replay read this chunk's start (every chip's slot header: its split block), and REST replayed
            for t in ttnn.get_device_tensors(plan.table):
                split = int(ttnn.to_torch(t)[0, 0, 0, _WORD_SPLIT_BLOCK])
                assert split == start // STRIPE, f"replay {k}: split block {split}, want {start // STRIPE}"
            assert all(chip == {1} for chip in _replay_status(rec["replay_buffer"])), f"replay {k}: REST not replayed"
            landing = _landing(mesh_device, plan, natural, max_rows)
            _verify(mesh_device, d.output, cache_sig[slot, 0], landing, poison_row=poison_row, label=f"replay {k}")
            logger.info(f"replay {k} (start {start}, slot {slot}): rows match")
    finally:
        ttnn.release_trace(mesh_device, tid)


def _pattern_rows(name, rng, mesh_shape, max_rows):
    """Per chip (row-major), the rows a synthetic top-k needs: one_owner (all from the next chip's stripes),
    local_only (only its own: local copies, no fabric), routing_ties (the chip opposite on both axes: on a ring both
    ways are equally short), edges (every owner's block, word and first / last row edges, the same on every chip) and
    duplicates (a few hot rows, each picked many times)."""
    R, C = mesh_shape
    n = R * C
    owner_rows = lambda o: np.flatnonzero((np.arange(max_rows) // STRIPE) % n == o)
    pick = lambda pool, k: rng.choice(pool, size=min(k, len(pool)), replace=False)
    if name == "one_owner":
        return [pick(owner_rows((d + 1) % n), 3000) for d in range(n)]
    if name == "local_only":
        return [pick(owner_rows(d), 3000) for d in range(n)]
    if name == "routing_ties":
        opposite = lambda d: ((d // C + R // 2) % R) * C + (d % C + C // 2) % C
        return [pick(owner_rows(opposite(d)), 3000) for d in range(n)]
    if name == "edges":
        blocks = np.array([o + n * b for o in range(n) for b in (0, 1, max_rows // STRIPE // n - 1)])
        rows = (blocks[:, None] * STRIPE + np.array([0, 31, 32, STRIPE - 1])).reshape(-1)
        return [np.unique(np.concatenate([rows, [0, max_rows - 1]])) for _ in range(n)]
    if name == "duplicates":
        hot = pick(np.arange(max_rows), 50)
        return [np.resize(hot, STRIPE * TOPK // 4) for _ in range(n)]
    raise ValueError(name)


def _case_patterns(mesh_device, fabric, pattern):
    """Synthetic top-k that stress the routing (one source, none, tied directions) and the landing (block and word
    edges, duplicates): every entry reads its row, nothing else written."""
    n = mesh_device.get_num_devices()
    max_rows = 8 * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=19)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    poison = _poison(mesh_device, d.output)
    natural = np.full((n, STRIPE * TOPK), max_rows, dtype=np.int64)
    for i, rows in enumerate(_pattern_rows(pattern, np.random.default_rng(23), tuple(mesh_device.shape), max_rows)):
        natural[i, : len(rows)] = rows
    natural = natural.reshape(n, STRIPE, TOPK)
    plan = d.plan(_indices(mesh_device, natural), chunk_start=max_rows - n * STRIPE)
    ttnn.copy(poison, d.output)
    d(cache, plan)
    ttnn.synchronize_device(mesh_device)
    _verify(
        mesh_device,
        d.output,
        _row_sums(mesh_device, cache, 2)[0, 0],
        _landing(mesh_device, plan, natural, max_rows),
        poison_row=_row_sums(mesh_device, poison, 0)[0, 0, 0],
        label=f"{fabric} {pattern}",
    )


def _case_determinism(mesh_device, fabric, source):
    """The model's dispatches (on its grid), each RUNS times back to back and traced, compared bitwise on device against
    the first run (measure/determinism.check_determinism): PREFIX routed and recorded on every call (the TX's dynamic
    slot choice against itself), then PREFIX + REST replayed (REST with packed ports), fp8 into the compact buffer. The
    first run's rows are exact, nothing else written. source: random top-k, every top-k entry valid (dense: the pools
    and credits under pressure), or a _pattern_rows pattern."""
    n = mesh_device.get_num_devices()
    max_rows = 8 * n * STRIPE
    split = 3 * n * STRIPE if source == "workspace" else max_rows
    cache, width, dtype = _cache(mesh_device, 1, split, "fp8", seed=37)
    sources = [_row_sums(mesh_device, cache, 2)[0, 0].view(n, -1, 2)]
    if source == "workspace":
        workspace = _cache(mesh_device, 1, max_rows - split, "fp8", seed=38)[0]
        sources.append(_row_sums(mesh_device, workspace, 2)[0, 0].view(n, -1, 2))
    d = Dispatch(mesh_device, max_rows, width, dtype)
    rng = np.random.default_rng(41)
    if source in ("random", "dense", "workspace"):
        natural = np.stack([rng.integers(0, max_rows, size=(STRIPE, TOPK)) for _ in range(n)])
        if source == "random":
            natural[:, :, 1024:] = max_rows
    else:
        natural = np.full((n, STRIPE * TOPK), max_rows, dtype=np.int64)
        for i, rows in enumerate(_pattern_rows(source, rng, tuple(mesh_device.shape), max_rows)):
            natural[i, : len(rows)] = rows
        natural = natural.reshape(n, STRIPE, TOPK)
    plan = d.plan(_indices(mesh_device, natural), chunk_start=3 * n * STRIPE)
    rec = dict(replay_buffer=d.replay_buffer(), replay_generation=5, core_grid=_top_rows(mesh_device))
    if source == "workspace":
        rec["workspace"] = workspace
    rest = d.variant("packed")
    poison = _poison(mesh_device, d.output)

    def bits():  # the buffer's bits (an exact typecast to bf16, as uint16: the compare is bitwise)
        b = ttnn.typecast(d.output, ttnn.bfloat16)
        u = ttnn.bitcast(b, ttnn.uint16)
        ttnn.deallocate(b)
        return u

    def routed():  # PREFIX, routed and recorded every call
        ttnn.copy(poison, d.output)
        d(cache, plan, part=1, replay=1, skip_exchange=True, **rec)
        return bits()

    def replayed():  # PREFIX and REST replayed from the record
        ttnn.copy(poison, d.output)
        d(cache, plan, part=1, replay=2, skip_exchange=True, **rec)
        d(cache, plan, part=2, replay=2, skip_exchange=True, **rec, **rest)
        return bits()

    # run 0: exchange and record; exact, nothing else written
    ttnn.copy(poison, d.output)
    d(cache, plan, part=1, replay=1, **rec)
    d(cache, plan, part=2, replay=2, skip_exchange=True, **rec, **rest)
    landing = _landing(mesh_device, plan, natural, max_rows)
    poison_row = _row_sums(mesh_device, poison, 0)[0, 0, 0]
    _verify(
        mesh_device, d.output, torch.cat(sources, dim=1).reshape(-1, 2), landing, poison_row=poison_row, label=source
    )
    for name, step in (("routed PREFIX", routed), ("replayed PREFIX + REST", replayed)):
        failure = check_determinism(mesh_device, step, lambda step=step: TracedStep(mesh_device, step))
        assert failure is None, f"{fabric} {source} {name}: {failure}"


def _replay_status(buf):
    """Per chip, the replay outcomes its recorders wrote on their last replaying call (word 2 of each header line: 1
    replayed, 2 routed). A record's header counts its recorders (word 0, with the magic in word 3); a record never
    written (zeros) has only the lines the routing calls wrote."""
    out = []
    for t in ttnn.get_device_tensors(buf):
        page0 = ttnn.to_torch(t)[0, 0, 0].to(torch.int64) & 0xFFFFFFFF
        recorders = int(page0[0]) if int(page0[3]) == 0x4B565032 else 63  # (worker_origin.hpp kRecMagicPT, "KVP2")
        out.append({int(page0[16 * (1 + r) + 2]) for r in range(recorders)} - ({0} if recorders == 63 else set()))
    return out


# Meshes the dispatch cannot serve, as (id, fabric config, submesh or None, links, the op's error): the support check
# must say so, and the op must raise on the host before it dispatches anything.
_UNSUPPORTED = [
    ("1d-8x4", ttnn.FabricConfig.FABRIC_1D, None, 2, "needs a 2D fabric"),
    # Rows 0-5 of the 8-row torus: the fabric's shortest route from row 0 to row 5 wraps through rows 7 and 6, outside
    # the submesh, where it has no channel.
    ("torus_xy-6x4", ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ((6, 4), (0, 0)), 2, "no channel on the fabric's route"),
    ("torus_xy-8x4-3link", ttnn.FabricConfig.FABRIC_2D_TORUS_XY, None, 3, "supports 1 or 2 links"),
]


def _assert_unsupported(mesh, links, error, expect_error):
    """The support check says no, and the op raises `error` on the host before it dispatches anything."""
    n = mesh.get_num_devices()
    max_rows = STRIPE * n * 4
    assert not ttnn.experimental.is_sparse_kv_dispatch_supported(mesh, STRIPE, max_rows, links)
    # (the routing checks run before the plan tensors': placeholders reach them)
    cache = _cache(mesh, 1, max_rows, "bf16", seed=0)[0]
    word = ttnn.from_torch(
        torch.zeros(1, 1, 1, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    sems = _semaphores(mesh)
    with expect_error(RuntimeError, error):
        ttnn.experimental.sparse_kv_dispatch(
            cache,
            output_tensor=cache,
            table=word,
            rank_table=word,
            inbox=word,
            stripe_chunk=STRIPE,
            max_rows=max_rows,
            fence_semaphore=sems[0],
            arrived_semaphore=sems[1],
            barrier_semaphore=sems[2],
            inbox_semaphore=sems[3],
            num_links=links,
        )


@run_for_blackhole()
@pytest.mark.parametrize(
    "device_params, mesh_device, submesh, links, error",
    [
        ({**_TORUS_XY, "fabric_config": config}, (8, 4), submesh, links, error)
        for _, config, submesh, links, error in _UNSUPPORTED
    ],
    ids=[case[0] for case in _UNSUPPORTED],
    indirect=["device_params", "mesh_device"],
)
def test_dispatch_unsupported(mesh_device, submesh, links, error, expect_error):
    mesh = (
        mesh_device
        if submesh is None
        else mesh_device.create_submesh(ttnn.MeshShape(*submesh[0]), ttnn.MeshCoordinate(*submesh[1]))
    )
    _assert_unsupported(mesh, links, error, expect_error)


@run_for_blackhole()
@pytest.mark.parametrize("device_params", [_TORUS_XY], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_dispatch_light_metal_after_warmup(mesh_device):
    """Capture needs a per-chip workload even when a merged dispatch is already cached."""
    n = mesh_device.get_num_devices()
    max_rows = n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "bf16", seed=1)
    dispatch = Dispatch(mesh_device, max_rows, width, dtype)
    plan = dispatch.plan(_indices(mesh_device, np.zeros((n, STRIPE, TOPK), dtype=np.int32)), chunk_start=0)
    dispatch(cache, plan)
    ttnn.synchronize_device(mesh_device)
    entries = mesh_device.num_program_cache_entries()
    ttnn.light_metal_begin_capture()
    try:
        dispatch(cache, plan)
        ttnn.synchronize_device(mesh_device)
    finally:
        capture = ttnn.light_metal_end_capture()
    if capture.is_empty():
        pytest.skip("Light Metal capture disabled in this build")
    assert mesh_device.num_program_cache_entries() == entries + 1
    dispatch(cache, plan)
    assert mesh_device.num_program_cache_entries() == entries + 1


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device_params", [_TORUS_XY], indirect=True)
@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
def test_dispatch_after_reshape(mesh_device, expect_error):
    """reshape() keeps the mesh id but moves every chip, so the routes cached for one view must not be served to
    another: after a dispatch on the 8x4, the 1x32 line must be refused, and the 8x4 must dispatch again once
    restored."""
    _case_parts(mesh_device, "torus_xy", split_slabs=3, replay="no_replay", slabs=8, sp_axis=0)
    mesh_device.reshape(ttnn.MeshShape(1, 32))
    try:
        _assert_unsupported(mesh_device, 2, "cannot route", expect_error)
    finally:
        mesh_device.reshape(ttnn.MeshShape(8, 4))
    _case_parts(mesh_device, "torus_xy", split_slabs=3, replay="no_replay", slabs=8, sp_axis=0)


@run_for_blackhole()
@pytest.mark.parametrize("device_params", [_BOX_FABRIC], indirect=True)
@pytest.mark.parametrize("mesh_device", [_BOX_MESH], indirect=True)
def test_dispatch_rejects(mesh_device, expect_error):
    """Each case changes one argument of a valid sparse_kv_plan or sparse_kv_dispatch call: the op must refuse it on the
    host with its check's message, so a weakened check fails here rather than sending wrong rows."""
    n = mesh_device.get_num_devices()
    max_rows = 4 * n * STRIPE
    cache, width, dtype = _cache(mesh_device, 1, max_rows, "bf16", seed=1)
    d = Dispatch(mesh_device, max_rows, width, dtype)
    idx = _indices(mesh_device, np.full((n, STRIPE, TOPK), max_rows))
    start = max_rows - n * STRIPE
    plan = d.plan(idx, chunk_start=start)
    d(cache, plan)  # the valid call: cases that change only runtime arguments hit its cached program
    replicate = dict(
        layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
    )

    def words(shape, dt=ttnn.uint32, mem=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=dt, memory_config=mem, **replicate)

    one_core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    l1 = ttnn.L1_MEMORY_CONFIG
    plan_cases = {
        "compact pages must fit": dict(compact_offset=0xFFFFFFFF),
        "must be below max_rows": dict(chunk_start=max_rows),
        "indices must be allocated in DRAM": dict(indices=ttnn.to_memory_config(idx, l1)),
        "indices must be UINT32 ROW_MAJOR": dict(indices=words((1, 1, STRIPE, TOPK), ttnn.int32)),
        "to be a multiple of 16": dict(indices=words((1, 1, STRIPE, TOPK - 8))),
        "its reduce chunk": dict(max_rows=max_rows + STRIPE),
        "not both": dict(chunk_start_tensor=words((1, 1, 1, 1))),
        "must be a 1-element UINT32 DRAM tensor": dict(chunk_start=None, chunk_start_tensor=words((1, 1, 1, 2))),
        "must not overlap the indices": dict(chunk_start=None, chunk_start_tensor=idx),
    }
    for error, change in plan_cases.items():
        kw = dict(indices=idx, stripe_chunk=STRIPE, max_rows=max_rows, chunk_start=start) | change
        with expect_error(RuntimeError, error):
            ttnn.experimental.sparse_kv_plan(kw.pop("indices"), **kw)
    half = max_rows // 2
    prefix = _cache(mesh_device, 1, half, "bf16", seed=2)[0]
    suffix = _cache(mesh_device, 1, half, "bf16", seed=3)[0]
    d(prefix, plan, workspace=suffix)
    split_error = "workspace split must be a whole slab"
    suffix_error = "workspace must hold exactly the virtual suffix"
    for error, source, workspace in [
        ("workspace must be disjoint", prefix, prefix),
        ("workspace must be row-sharded", prefix, _poison(mesh_device, suffix)),
        (split_error, cache, suffix),
        (split_error, _cache(mesh_device, 1, half + 32 * n, "bf16", seed=4)[0], suffix),
        (suffix_error, prefix, cache),
        (suffix_error, prefix, _cache(mesh_device, 1, half, "fp8", seed=5)[0]),
    ]:
        with expect_error(RuntimeError, error):
            d(source, plan, workspace=workspace)
    dispatch_cases = {
        "positive multiple of 32": dict(stripe_chunk=100),
        "max_rows must be whole slabs": dict(max_rows=max_rows + STRIPE),
        "sp_axis must be 0 or 1": dict(sp_axis=2),
        "replay must be 0": dict(replay=3),
        "replay needs replay_buffer": dict(replay=1),
        "replay=2 needs skip_exchange": dict(replay=2, replay_buffer=d.replay_buffer()),
        "not a sparse_kv_dispatch_replay_spec tensor": dict(replay=1, replay_buffer=d.inbox),
        "part must be 0": dict(part=3),
        "core_grid has 1": dict(core_grid=one_core),
        "input needs at least": dict(max_rows=2 * max_rows),
        "output must be": dict(output_tensor=words((2, 1, 32, 16))),
        "table and inbox must be": dict(inbox=plan.rank),
        "rank table for this cache": dict(rank_table=plan.table),
        "batch_index_tensor must be one UINT32": dict(batch_index_tensor=words((1, 1, 1, 2))),
        "semaphores must differ": dict(arrived_semaphore=d.sems[0]),
        "semaphores must cover its core grid": dict(
            fence_semaphore=ttnn.create_global_semaphore(mesh_device, one_core, 0, ttnn.BufferType.L1_SMALL)
        ),
        "sharded over its rows across every chip": dict(input=_poison(mesh_device, cache)),
        "output must not overlap the cache it reads": dict(output_tensor=cache),
        "table and inbox must not overlap": dict(inbox=plan.table),
        "batch_index 1 >= cache batch 1": dict(batch_index=1),
        "rank_table must be DRAM interleaved": dict(rank_table=ttnn.to_memory_config(plan.rank, l1)),
        "output rows must match the input's": dict(
            output_tensor=ttnn.experimental.sparse_kv_dispatch_create_output_buffer(
                mesh_device,
                distinct_rows=STRIPE,
                max_rows=max_rows,
                stripe_chunk=STRIPE,
                row_width=width + 32,
                dtype=dtype,
            )
        ),
    }
    for error, change in dispatch_cases.items():
        kw = dict(change)
        with expect_error(RuntimeError, error):
            d(kw.pop("input", cache), plan, **kw)

    # Truncating the 656-byte scaled FP8 row must preserve all four scales.
    fp8, _, dtype = _cache(mesh_device, 1, max_rows, "fp8", seed=6)
    no_scales = ttnn.empty(
        (1, 1, d.output.shape[2], 512), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device
    )
    with expect_error(RuntimeError, "output rows must match"):
        d(fp8, plan, output_tensor=no_scales)


def _traced_us(mesh_device, fn, n=10):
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


# The GLM-5.3 1M-token cache of a 4x4 stage: 2560-token chunks (16 chips x 160 query rows), 160-row blocks.
_STAGE_CACHE_ROWS = 1_041_920
_STAGE_CHUNK_START = 1_039_360
# Per top-k source and step: the most each may take on the [RING, RING] carve (traced, us).
_STEPS = ("plan", "dispatch all rows", "dispatch prefix", "dispatch rest, one program")
_RING_RING_4X4_PERF_CEILING_US = {
    "random": dict(zip(_STEPS, (152, 96, 96, 33))),
    "14": dict(zip(_STEPS, (142, 192, 182, 63))),
    "62": dict(zip(_STEPS, (148, 585, 576, 60))),
}


def _stage_topk(source, n):
    """[n, 160, TOPK] top-k into the stage cache: 3000 random rows a chip, or one layer of the staged GLM-5.3 1M top-k
    (the first 2560 of the trace's 5120 query rows, whose rows all lie below the chunk's end)."""
    if source == "random":
        rng = np.random.default_rng(7)
        natural = np.full((n, STRIPE * TOPK), _STAGE_CACHE_ROWS, dtype=np.int64)
        natural[:, :3000] = [rng.choice(_STAGE_CACHE_ROWS, size=3000, replace=False) for _ in range(n)]
        return natural.reshape(n, STRIPE, TOPK)
    return glm_1m_topk(source).reshape(-1, TOPK)[: n * STRIPE].reshape(n, STRIPE, TOPK)


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", [{**_TORUS_XY, "require_exact_physical_num_devices": True}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 4)], ids=["4x4"], indirect=True)
@pytest.mark.parametrize("source", ["random", "14", "62"], ids=["random", "glm_l14", "glm_l62"])
def test_dispatch_ring_ring_4x4_perf(mesh_device, source):
    """Traced time of the plan and the dispatch (all rows, prefix, rest; replayed, on the model's grid with SP on axis
    0, REST with packed ports) at a 4x4 stage's 1M cache on the 16-chip [RING, RING] carve, each step gated by its
    ceiling."""
    require_high_power("[RING, RING] 4x4 sparse KV dispatch perf")
    n = mesh_device.get_num_devices()
    natural = _stage_topk(source, n)
    cache, width, dtype = _cache(mesh_device, 2, _STAGE_CACHE_ROWS, "fp8", seed=5)
    d = Dispatch(mesh_device, _STAGE_CACHE_ROWS, width, dtype)
    idx = _indices(mesh_device, natural)
    plan = d.plan(idx, chunk_start=_STAGE_CHUNK_START)
    grid = dict(core_grid=_top_rows(mesh_device), sp_axis=0, batch_index=1)
    rec = dict(replay_buffer=d.replay_buffer(), replay_generation=1)
    d(cache, plan, part=0, replay=1, **rec, **grid)  # (exchange and record once; every timed call replays)
    ttnn.synchronize_device(mesh_device)
    replayed = dict(replay=2, skip_exchange=True, **rec, **grid)
    rest = dict(replayed, **d.variant("packed"))

    def plan_step():
        p = d.plan(idx, chunk_start=_STAGE_CHUNK_START)
        for t in (p.table, p.pages, p.rank):
            ttnn.deallocate(t)

    steps = {
        "plan": plan_step,
        "dispatch all rows": lambda: d(cache, plan, part=0, **replayed),
        "dispatch prefix": lambda: d(cache, plan, part=1, **replayed),
        "dispatch rest, one program": lambda: d(cache, plan, part=2, **rest),
    }
    measured = {name: _traced_us(mesh_device, fn) for name, fn in steps.items()}
    for name, us in measured.items():
        logger.info(f"SPARSE_KV_DISPATCH_PERF carve topk={source} step={name}: {us:.1f} us")
    ceilings = _RING_RING_4X4_PERF_CEILING_US[source]
    over = {name: (round(us, 1), ceilings[name]) for name, us in measured.items() if us > ceilings[name]}
    assert_perf_gate(not over, f"{source} steps over their ceiling (measured, ceiling us): {over}")


# Tiers (test_dispatch_tier's smoke / full): the cases of one fabric in one mesh open, cheapest first. smoke: the
# model's paths (PREFIX routed + record, REST replayed with packed ports on the model grid; a plain replay),
# determinism, one fabric with a line axis, and the 2D mesh fabric every box (Galaxy, LoudBox, QuietBox) has; full:
# every exact / parts / patterns / traced / determinism case on torus XY, and the model paths, a bf16 exact case and the
# routing patterns on the others.
_SMOKE = {
    "torus_xy": [
        ("parts", dict(split_slabs=3, replay="replay_model", slabs=8, sp_axis=0)),
        ("parts", dict(split_slabs=3, replay="replay", slabs=8, sp_axis=0)),
        ("determinism", dict(source="random")),
        ("determinism", dict(source="dense")),
        ("determinism", dict(source="routing_ties")),
    ],
    **{f: [("parts", dict(split_slabs=3, replay="replay_model", slabs=8, sp_axis=0))] for f in ("torus_x", "mesh_2d")},
}
_FULL = {
    "torus_xy": [("exact", dict(kv_fmt=f, slabs=s, picks=p)) for f in ("fp8", "bf16") for s, p in ((4, 300), (8, 2048))]
    + [
        ("parts", dict(split_slabs=sp, replay=r, slabs=8, sp_axis=0))
        for sp in (0, 3, 7)
        for r in ("no_replay", "replay", "replay_model", "replay_fallback", "replay_stale")
    ]
    + [("parts", dict(split_slabs=sp, replay="replay", slabs=4, sp_axis=0)) for sp in (0, 3)]
    + [("traced", {})]
    + [("determinism", dict(source=s)) for s in ("random", "dense", "routing_ties", "workspace")]
    + [("patterns", dict(pattern=p)) for p in ("one_owner", "local_only", "routing_ties", "edges", "duplicates")],
    **{
        f: [
            ("parts", dict(split_slabs=3, replay=r, slabs=8, sp_axis=0))
            for r in ("no_replay", "replay_model", "replay")
        ]
        + [("exact", dict(kv_fmt="bf16", slabs=4, picks=300))]
        + ([("vk", {})] if f == "torus_x" else [])
        + [("patterns", dict(pattern=p)) for p in ("one_owner", "routing_ties", "edges")]
        for f in ("torus_x", "torus_y", "mesh_2d")
    },
}


_CASES = {
    "exact": _case_exact,
    "vk": _case_vk,
    "parts": _case_parts,
    "traced": _case_traced,
    "patterns": _case_patterns,
    "determinism": _case_determinism,
}


def tier_cases(tier, fabric):
    return (_SMOKE if tier == "smoke" else _FULL).get(fabric, [])


@run_for_blackhole()
@pytest.mark.timeout(1800)
@_FABRIC_PARAMS
@_MESHES
@pytest.mark.parametrize("tier", ["smoke", "full"])
def test_dispatch_tier(mesh_device, fabric, tier):
    """The tier's cases for this fabric in one mesh open: smoke the model's paths, full every case (_SMOKE, _FULL)."""
    cases = tier_cases(tier, fabric)
    if not cases:
        pytest.skip(f"no {tier} cases on {fabric}")
    _WEIGHTS.clear()
    try:
        for name, params in cases:  # (the first failure stops the tier: the mesh's state may be mid-call)
            t0 = time.time()
            logger.info(f"dispatch tier {tier} {fabric}: {name} {params}")
            try:
                _CASES[name](mesh_device, fabric, **params)
            except pytest.skip.Exception as e:
                pytest.fail(f"{name} {params} skipped, but every case a tier lists must run: {e}")
            logger.info(f"dispatch tier {tier} {fabric}: {name} passed in {time.time() - t0:.1f} s")
    finally:
        _WEIGHTS.clear()


@run_for_blackhole()
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device,device_params", [((8, 4), _fabric_params("torus_xy"))], indirect=True)
def test_dispatch_rebinds_kv_suffix(mesh_device):
    """Bitwise local and remote rows across the split, fresh and recorded.
    Change slot and KV suffix address between calls on the cached program.
    """
    mesh = mesh_device
    n = mesh.get_num_devices()
    mesh.enable_program_cache()
    split = 2 * n * STRIPE
    total = 2 * split
    cache, width, dtype = _cache(mesh, 2, split, "fp8", seed=117)
    suffixes = [_cache(mesh, 1, split, "fp8", seed=i)[0] for i in (42, 43)]
    d = Dispatch(mesh, total, width, dtype)
    natural = np.full((n, STRIPE, TOPK), total, dtype=np.int32)
    # Each requester needs both sources on every chip, including itself.
    picks = np.arange(total).reshape(STRIPE, -1)
    natural[:, :, : picks.shape[1]] = picks
    plan = d.plan(_indices(mesh, natural), split)
    landing = _landing(mesh, plan, natural, total)
    poison = _poison(mesh, d.output)

    def raw(t):
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).contiguous().view(torch.uint8)

    before = raw(cache)
    snapshots = [raw(w) for w in suffixes]
    assert suffixes[0].buffer_address() != suffixes[1].buffer_address()
    a = before.view(n, 2, -1, width)
    sentinel = raw(poison)[0, 0, 0]
    for part in (0, 1, 2):
        for replay in (0, 1, 2):
            for slot, w in enumerate(suffixes):
                ttnn.copy(poison, d.output)
                d(
                    cache,
                    plan,
                    slot=slot,
                    workspace=w,
                    part=part,
                    skip_exchange=replay == 2,
                    replay=replay,
                    replay_buffer=d.replay_buffer() if replay else None,
                    replay_generation=100 + part,
                )
                out = raw(d.output)[:, 0]
                if slot == 0:
                    entries = mesh.num_program_cache_entries()
                else:
                    assert mesh.num_program_cache_entries() == entries
                virtual = torch.cat([a[:, slot], snapshots[slot][:, 0]], dim=1).reshape(-1, width)
                for chip, (pages, rows, ids) in enumerate(landing):
                    keep = (
                        (ids < split)
                        if part == 1
                        else (ids >= split)
                        if part == 2
                        else torch.ones_like(ids, dtype=torch.bool)
                    )
                    assert torch.equal(out[chip, pages[keep]], virtual[rows[keep]]), (part, replay, slot, chip)
                    assert (out[chip, pages[~keep]] == sentinel).all()
    # Land just the second bank in a reserved tail. Every requester needs local and remote
    # rows. Invalid indices stay masked, and the first bank must remain untouched.
    selected = natural.copy()
    selected[selected >= split] = -1
    idx = _indices(mesh, selected)
    shifted = Plan(idx, split, compact_offset=split)
    ttnn.copy(poison, d.output)
    tail = Dispatch(mesh, split, width, dtype)
    tail.output = d.output
    tail(suffixes[0], shifted)
    got = raw(d.output)[:, 0]
    assert (got[:, :split] == sentinel).all()
    for chip, (pages, rows, _) in enumerate(_landing(mesh, shifted, selected, split)):
        assert pages.min() == split and pages.max() == total - 1
        assert torch.equal(got[chip, pages], snapshots[0].reshape(-1, width)[rows])
        ids = ttnn.to_torch(ttnn.get_device_tensors(shifted.pages)[chip]).reshape(-1).long()
        assert ((ids[torch.from_numpy(selected[chip].reshape(-1)) < 0] & 0xFFFFFFFF) == 0xFFFFFFFF).all()
    assert torch.equal(before, raw(cache))
    for snapshot, suffix in zip(snapshots, suffixes, strict=True):
        assert torch.equal(snapshot, raw(suffix))

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The cache-facing pieces of a prefill pass of fewer rows than the cache's period (the short stack;
models/demos/deepseek_v3_d_p/tt/hy4/restripe.py), each alone, eager, values against the host, before any stack runs
them. goal50/sp/NOTES.md.

    test_host_*                  CPU: the re-stripe index (no device)
    test_indexer_score           rung 1: ring_indexer_score_dsa as the stack calls it, at the long shape (the op as
                                 it was) and at the short ones (query_slab_rows): the key cache in 128-row stripes
                                 over the 32 chips, the queries of a 4,096 / 1,024 / 2,048-row pass; the scores against
                                 the host on every chip, host scalars and the metadata tensors a trace uses
    test_row_gather_one_chip     rung 2a: the row gather (ttnn.embedding, a row-major table, tiled output) on one chip
    test_restriped_writes        rung 2b: CacheRestripe.rows on the 32 chips (the SP gather, the row gather) and the
                                 two cache writes behind it (index keys, packed scaled-FP8 latent rows), read back:
                                 the rows a full-period pass's writer call leaves, bit for bit

On the mock (HY4_MOCK=1) the device tests compile their programs and check nothing. Lines start with HY4_SP.
Env: HY4_SP_SHAPES ("long,1024,2048"), HY4_SP_SEQ (cache positions, 16384), HY4_SP_REPLAYS (20).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.hy4 import restripe as RS
from models.demos.deepseek_v3_d_p.tt.hy4.kv_cache import KvStripe, read_chip_slabs
from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_chip_position, rotated_chip_positions
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
SP, TP, CHIPS = 8, 4, 32
PERIOD, BLOCK = 4096, 128  # the cache's geometry: 128-token blocks over 32 chips
SHAPES = [s for s in os.environ.get("HY4_SP_SHAPES", "long,1024,2048").split(",") if s]
SEQ = int(os.environ.get("HY4_SP_SEQ", "16384"))
REPLAYS = int(os.environ.get("HY4_SP_REPLAYS", "20"))
HEADS, DIM = 32, 128  # Hy4's index heads and index head dim

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=64 << 20), MESH)],
    indirect=True,
    ids=["8x4"],
)
one_chip = pytest.mark.parametrize("device_params, mesh_device", [({}, (1, 1))], indirect=True, ids=["1x1"])


# ------------------------------------------------------------------------------------------------ host
def test_host_restripe_index():
    """Every position of a short pass is carried by exactly one slab row of the cache's geometry, and the index
    names the gathered row that holds it; every other slab row is 0 and its position lies behind the pass."""
    for slab, starts in ((128, (0, 512, 1024, 4096 + 1536, 8192 - 512, 96, 4096 + 544)), (256, (0, 512, 6144, 32))):
        chunk = SP * slab
        for start in starts:
            index = RS.index_host(start, SP, slab, PERIOD // SP)
            assert torch.equal(index, RS.index_host_reference(start, SP, slab, PERIOD // SP)), (slab, start)
            gathered = RS.positions_host(start, SP, slab)  # the position each gathered row carries
            assert gathered.tolist() == [p for row in rotated_chip_positions(start, SP, slab) for p in row], (
                slab,
                start,
            )
            assert sorted(gathered.tolist()) == list(range(start, start + chunk)), (slab, start)
            seen = []
            for r in range(SP):
                for j in range(PERIOD // SP):
                    pos = rotated_chip_position(start, SP, PERIOD // SP, r, j)
                    if start <= pos < start + chunk:
                        assert int(gathered[index[r, j]]) == pos, (slab, start, r, j)
                        seen.append(pos)
                    else:
                        assert pos >= start + chunk and int(index[r, j]) == 0, (slab, start, r, j, pos)
            assert sorted(seen) == list(range(start, start + chunk)), (slab, start)


def test_host_restripe_lands_in_the_stripe():
    """The slab a chip's writer window takes its rows from holds, for the pass's positions, the rows of the positions
    the cache's stripe gives that chip (KvStripe: chip = (p // 128) % 32)."""
    stripe = KvStripe(sp=SP, tp=TP)
    for slab, start in ((128, 4096 + 1536), (128, 96), (256, 6144 + 512)):
        chunk = SP * slab
        for r in range(SP):
            for j in range(PERIOD // SP):
                pos = rotated_chip_position(start, SP, PERIOD // SP, r, j)
                if start <= pos < start + chunk:
                    assert int(stripe.chip(pos)) // TP == r, (slab, start, r, j, pos)


def test_host_stack_choice():
    """A pass goes to the stack with the fewest rows that holds it; a short stack on caches of its own takes none."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel

    model = PrefillDecodeModel.__new__(PrefillDecodeModel)
    model.stacks = [{"rows": 4096, "pf": "long"}, {"rows": 1024, "pf": "short"}]
    model.short_routed = True
    assert [model._stack_for(n) for n in (1, 32, 956, 1024, 1025, 1600, 4096)] == ["short"] * 4 + ["long"] * 3
    assert (model.stacks[0]["passes"], model.stacks[1]["passes"]) == (3, 4)
    model.short_routed = False  # (the ladder's R1 / R2: the second stack on caches of its own)
    assert [model._stack_for(n) for n in (32, 1024, 4096)] == ["long"] * 3
    model.stacks, model.short_routed = [{"rows": 2048, "pf": "alone"}], True  # (the short stack alone)
    assert model._stack_for(2048) == "alone"
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only, no device error text
        model._stack_for(2049)


def test_host_short_twice():
    """HY4_SHORT_TWICE: a pass of more than the short stack's rows and at most twice as many is two runs of the short
    stack, cut on the grid; every other pass is one run of the stack it had."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel

    model = PrefillDecodeModel.__new__(PrefillDecodeModel)
    model.stacks = [{"rows": 4096, "pf": "long"}, {"rows": 1024, "pf": "short"}]
    model.short_routed, model.prefill_grid, model.twice = True, 512, 0
    plan = lambda start, end: [(a, b, model._stack_for(b - a)) for a, b in model._pass_runs(start, end)]
    model.short_twice = False
    assert plan(95744, 97300) == [(95744, 97300, "long")]
    model.short_twice = True
    assert plan(95744, 96700) == [(95744, 96700, "short")]  # (956 tokens: one short run, as without the switch)
    assert plan(95744, 96768) == [(95744, 96768, "short")]  # (1,024)
    assert plan(95744, 96769) == [(95744, 96768, "short"), (96768, 96769, "short")]  # (1,025)
    assert plan(95744, 97300) == [(95744, 96768, "short"), (96768, 97300, "short")]  # (1,556)
    assert plan(94208, 96256) == [(94208, 95232, "short"), (95232, 96256, "short")]  # (2,048)
    assert plan(94208, 96257) == [(94208, 96257, "long")]  # (2,049)
    assert plan(0, 4096) == [(0, 4096, "long")]
    assert model.twice == 3
    for a, b, _ in plan(95744, 97300):
        assert a % model.prefill_grid == 0 and 0 < b - a <= 1024
    model.short_routed = False  # (a second stack on caches of its own takes no pass)
    assert plan(95744, 97300) == [(95744, 97300, "long")]
    model.stacks, model.short_routed = [{"rows": 1024, "pf": "alone"}], True  # (the short stack alone)
    assert plan(0, 1024) == [(0, 1024, "alone")]


def test_host_three_stacks():
    """Two short stacks beside the long one (prefill_short "1024,2048"): a pass runs on the stack with the fewest rows
    that holds it; HY4_SHORT_TWICE then cuts nothing (the 2,048-row stack takes 1,025 .. 2,048 tokens in one run);
    the switch's forms, the work ranges, the trace region and its check before a later capture."""
    from models.experimental.hy4_preview.fused.model import prefill_decode_model as M

    model = M.PrefillDecodeModel.__new__(M.PrefillDecodeModel)
    model.stacks = [{"rows": 4096, "pf": "long"}, {"rows": 1024, "pf": "short"}, {"rows": 2048, "pf": "mid"}]
    model.short_routed, model.prefill_grid, model.twice = True, 512, 0
    plan = lambda start, end: [(a, b, model._stack_for(b - a)) for a, b in model._pass_runs(start, end)]
    for model.short_twice in (False, True):
        assert plan(95744, 96768) == [(95744, 96768, "short")]  # (1,024)
        assert plan(95744, 96769) == [(95744, 96769, "mid")]  # (1,025)
        assert plan(94208, 96256) == [(94208, 96256, "mid")]  # (2,048)
        assert plan(94208, 96257) == [(94208, 96257, "long")]  # (2,049)
        assert plan(0, 4096) == [(0, 4096, "long")]
    assert model.twice == 0 and [s["passes"] for s in model.stacks] == [4, 2, 4]
    assert M._ints(None) == M._ints("") == M._ints(0) == [] and M._ints(1024) == M._ints("1024") == [1024]
    assert M._ints("1024,2048") == M._ints([1024, 2048]) == [1024, 2048] and M._ints("350,700") == [350, 700]
    # the trace region: as it was with the default programs; a stack's 64 MB and 16 with the fused ones
    assert M.trace_region_bytes(1, False) == M.trace_region_bytes(1, True) == M.TRACE_REGION
    assert M.trace_region_bytes(2, False) == M.TRACE_REGION_TWO
    assert (M.trace_region_bytes(2, True) >> 20, M.trace_region_bytes(3, True) >> 20) == (144, 208)
    with pytest.raises(AssertionError):  # allow-pytest.raises: host-only, no device error text
        M.trace_region_bytes(3, False)
    # before a later capture: the first stack's trace once for each capture still to come, and the decode side's 8 MB
    room = M.PrefillDecodeModel._trace_room
    room((51, 208), (51, 208), 2, 1)  # (the measured form: 51 MB a stack; 2 x 52 + 8 = 112 <= 157)
    room((51, 208), (97, 208), 1, 2)
    room((51, 144), (51, 144), 1, 1)
    room((146, 320), (146, 320), 1, 1)  # (the two-stack form of record with the default programs: 155 <= 174)
    room(None, None, 2, 1)  # (a device that does not say: no check)
    for first, now, captures in (((51, 144), (51, 144), 2), ((146, 320), (146, 320), 2), ((51, 208), (150, 208), 1)):
        with pytest.raises(AssertionError):  # allow-pytest.raises: host-only, no device error text
            room(first, now, captures, 1)


# ------------------------------------------------------------------------------------------------ helpers
def per_chip(mesh, host, dtype, layout, memory_config=None):
    """host [32, ...]: one slice a chip (row-major mesh order)."""
    return ttnn.from_torch(
        host,
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def chips(t):
    return [ttnn.to_torch(c) for c in ttnn.get_device_tensors(t)]


def u32(mesh, value):
    return ttnn.from_torch(
        torch.tensor([[[[int(value)]]]], dtype=torch.int64),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def nd_sharded(mesh, width):
    """The caches' memory layout: 32-row shards round-robin over the chip's DRAM banks."""
    banks = mesh.dram_grid_size().x
    cores = [ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)]
    spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, 32, width],
        grid=ttnn.CoreRangeSet(cores),
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    return ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=spec)


def query_positions(sq, start):
    """[32, sq]: the position of every query row of every chip of a pass of 32 * sq rows from ``start``: SP rank r
    holds the rank's rotated slab, TP column c its window c."""
    slab = sq * TP
    rows = rotated_chip_positions(start, SP, slab)
    return torch.tensor([rows[r][c * sq : (c + 1) * sq] for r in range(SP) for c in range(TP)])


def score_ref(q, w, k_nat, positions, kv_len):
    """q [32 chips, H, sq, D], w [32, sq, H], k_nat [T, D] -> [32, sq, kv_len]: sum over heads of
    relu(q . k) * w, -inf where the key lies behind the query's position."""
    k = k_nat[:kv_len].float()
    out = torch.zeros(q.shape[0], q.shape[2], kv_len)
    for h in range(q.shape[1]):
        out += torch.relu(q[:, h].float() @ k.T) * w[:, :, h : h + 1].float()
    future = torch.arange(kv_len).view(1, 1, -1) > positions.unsqueeze(-1)
    return out.masked_fill(future, float("-inf"))


# ------------------------------------------------------------------------------------------------ rung 1
@galaxy
@pytest.mark.timeout(0)
@pytest.mark.parametrize("shape", SHAPES)
def test_indexer_score(mesh_device, shape):
    from models.demos.deepseek_v3_d_p.tt.mla.mla_config import get_indexer_key_chunk
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import clear_tt_ccl_cache, get_tt_ccl, per_axis_topology

    mesh = mesh_device
    chunk = PERIOD if shape == "long" else int(shape)
    sq = chunk // CHIPS
    short = chunk != PERIOD
    slots, layers, layer = 2, 2, 1  # the cache's slots: user 0, two full-indexer layers; this layer's is slot 1
    gen = torch.Generator().manual_seed(11)
    k_nat = torch.randn(slots, SEQ, DIM, generator=gen).to(torch.bfloat16)
    stripe = KvStripe(sp=SP, tp=TP)
    k_host = torch.stack([stripe.stripe(k_nat[s], SEQ) for s in range(slots)], dim=1)  # [32, slots, rows, D]
    tt_ccl = get_tt_ccl(mesh)
    try:
        k_plain = per_chip(mesh, k_host.reshape(CHIPS * slots, 1, SEQ // CHIPS, DIM), ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
        k_local = ttnn.to_memory_config(k_plain, nd_sharded(mesh, DIM))
        ttnn.deallocate(k_plain)
        k_full = tt_ccl.get_indexer_ring_k_buffer(local_k=k_local, sp_axis=None)
        qc = 64 if sq % 64 == 0 else 32
        cfg = ttnn.IndexerScoreProgramConfig(
            q_chunk_size=qc, k_chunk_size=min(get_indexer_key_chunk(HEADS), chunk), head_group_size=0
        )
        geometry = (
            dict(block_cyclic_chunk_local=BLOCK, query_slab_rows=sq * TP)
            if short
            else dict(block_cyclic_chunk_local=sq)
        )
        starts = [0, PERIOD + 1536, 2 * PERIOD - 512] + ([PERIOD + 96] if short else [])
        if is_mock():
            starts = starts[:1]
        lines = []
        for start in starts:
            for real in (chunk, 200):
                end = start + real
                valid = min(start + chunk, -(-end // 32) * 32)
                q_h = torch.randn(CHIPS, HEADS, sq, DIM, generator=gen).to(torch.bfloat16)
                w_h = torch.randn(CHIPS, 1, sq, HEADS, generator=gen).to(torch.bfloat16)
                q = per_chip(mesh, q_h, ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
                w = per_chip(mesh, w_h, ttnn.bfloat16, ttnn.TILE_LAYOUT)
                common = dict(
                    cluster_axis=None,
                    topology=per_axis_topology()[0],
                    num_links=2,
                    program_config=cfg,
                    index_cache_num_layers=layers,
                    index_cache_layer_idx=layer,
                    seq_subshard_axis=None,
                    block_cyclic_sp_axis=None,
                    block_cyclic_cache_tp_sharded=False,
                    full_mesh_outer_axis=0,
                    **geometry,
                )
                forms = {
                    "host scalars": dict(chunk_start_idx=start, kv_len=valid, cache_batch_idx=layer),
                    "metadata": dict(
                        chunk_start_idx_tensor=u32(mesh, start),
                        valid_end_tensor=u32(mesh, end),
                        cache_batch_idx_tensor=u32(mesh, 0),
                    ),
                }
                ref = None
                for form, kwargs in forms.items():
                    out = ttnn.experimental.ring_indexer_score_dsa(
                        q,
                        k_full,
                        w,
                        k_local,
                        tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=None),
                        **common,
                        **kwargs,
                    )
                    ttnn.synchronize_device(mesh)
                    if is_mock():
                        lines.append(f"{form}: compiled, {tuple(out.shape)}")
                        continue
                    got = torch.stack([c.reshape(sq, -1)[:, :valid].float() for c in chips(out)])
                    if ref is None:
                        ref = score_ref(q_h, w_h[:, 0], k_nat[layer], query_positions(sq, start), valid)
                    masked = torch.isinf(ref)
                    same_mask = bool(torch.equal(got <= torch.finfo(torch.bfloat16).min, masked))
                    a, b = got[~masked].double(), ref[~masked].double()
                    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
                    worst = min(
                        torch.corrcoef(torch.stack([got[c][~masked[c]].double(), ref[c][~masked[c]].double()]))[
                            0, 1
                        ].item()
                        for c in range(CHIPS)
                    )
                    lines.append(
                        f"start {start}, {real} real tokens, {form}: masked columns equal {same_mask}, scores PCC "
                        f"{pcc:.6f} (worst chip {worst:.6f}), {int((~masked).sum())} visible scores"
                    )
                    assert same_mask and worst > 0.99, lines[-1]
                    ttnn.deallocate(out)
                ttnn.deallocate(q)
                ttnn.deallocate(w)
        for line in lines:
            logger.info(
                f"HY4_SP indexer score [{shape}: {sq} query rows a chip, keys {BLOCK} x {CHIPS}, {SEQ} positions] {line}"
            )
    finally:
        clear_tt_ccl_cache()


# ------------------------------------------------------------------------------------------------ rung 2a
@one_chip
@pytest.mark.timeout(0)
def test_row_gather_one_chip(mesh_device):
    """ttnn.embedding as the re-stripe uses it: a row-major bf16 table of a short pass's rows, the cache geometry's
    512 rows gathered by a uint32 index, tiled output. One chip, no fabric."""
    mesh = mesh_device
    gen = torch.Generator().manual_seed(3)
    for rows, width in ((1024, 576), (1024, 128), (2048, 576), (2048, 128)):
        table_h = torch.randn(1, 1, rows, width, generator=gen).to(torch.bfloat16)
        idx_h = torch.randint(0, rows, (1, 512), generator=gen)
        table = ttnn.from_torch(
            table_h,
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        idx = ttnn.from_torch(
            idx_h.to(torch.int32),
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        times = []
        for _ in range(4):
            t0 = time.perf_counter()
            out = ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.synchronize_device(mesh)
            times.append(1e3 * (time.perf_counter() - t0))
        if is_mock():
            logger.info(
                f"HY4_SP row gather, one chip, table [{rows}, {width}]: compiled, {tuple(out.shape)} {out.layout}"
            )
            continue
        got = ttnn.to_torch(out).reshape(512, width)
        equal = bool(torch.equal(got.float(), table_h[0, 0][idx_h[0]].float()))
        logger.info(
            f"HY4_SP row gather, one chip, table [{rows}, {width}] row-major, 512 rows: equal to the table's rows "
            f"{equal}; eager {min(times[1:]):.3f} ms (wall, the first run {times[0]:.1f} ms)"
        )
        assert equal


# ------------------------------------------------------------------------------------------------ rung 2b
@galaxy
@pytest.mark.timeout(0)
@pytest.mark.parametrize("shape", [s for s in SHAPES if s != "long"])
def test_restriped_writes(mesh_device, shape):
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.tt_ccl import clear_tt_ccl_cache, get_tt_ccl
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache

    mesh = mesh_device
    chunk = int(shape)
    slab, cache_slab = chunk // SP, PERIOD // SP
    stripe = KvStripe(sp=SP, tp=TP)
    gen = torch.Generator().manual_seed(7)
    tt_ccl = get_tt_ccl(mesh)
    update = ttnn.experimental.deepseek_prefill.update_padded_kv_cache
    try:
        rs = RS.CacheRestripe(mesh, tt_ccl, sp_axis=0, tp_axis=1, chunk=chunk, cache_chunk=PERIOD, num_links=2)
        # the two caches, as the adapter allocates them: slot 0 takes the short pass's rows, slot 1 the same
        # positions through a full-period writer call (the reference)
        index = init_kvpe_cache(
            DIM,
            mesh,
            SEQ,
            list(MESH),
            0,
            2,
            num_users=1,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            tp_axis=1,
            bank_aligned=True,
        )
        kvpe = init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.SCALED_FP8,
            hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
            mesh_device=mesh,
            seq_len=SEQ,
            mesh_shape=list(MESH),
            sp_axis=0,
            num_kvpe_cache_layers=2,
            num_users=1,
            tp_axis=1,
            bank_aligned=True,
        )
        ttnn.synchronize_device(mesh)

        def rank_rows(by_position, start, rows):
            """[32, 1, rows, W]: per chip its SP rank's slab of a pass of 8 * rows rows from ``start``."""
            pos = torch.tensor(rotated_chip_positions(start, SP, rows))  # [sp, rows]
            return by_position[pos].repeat_interleave(TP, dim=0).unsqueeze(1)

        def write_keys(t, slot, start, end):
            k = ttnn.typecast(t, ttnn.bfloat8_b)
            update(
                index,
                k,
                slot_idx=0,
                layer_idx=slot,
                num_layers=2,
                kv_actual_global=start,
                cluster_axis=0,
                valid_global=end,
                tp_axis=1,
            )
            ttnn.deallocate(k)

        def write_latent(t, slot, start, end):
            rows = t.shape[2]
            nope = ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows, 512], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            rope = ttnn.slice(t, [0, 0, 0, 512], [1, 1, rows, 576], memory_config=ttnn.DRAM_MEMORY_CONFIG)
            values, scales, rope_t = kvpe.prepare_scaled_fp8_inputs(nope, rope, keep_rope_tiled=True)
            update(
                kvpe.storage,
                values,
                slot_idx=0,
                layer_idx=slot,
                num_layers=2,
                kv_actual_global=start,
                cluster_axis=0,
                valid_global=end,
                tp_axis=1,
                rope=rope_t,
                scales=scales,
            )
            for x in (nope, rope, values, scales):
                ttnn.deallocate(x)

        cases = [(0, chunk), (512, chunk), (PERIOD + 1536, 200), (2 * PERIOD - 512, chunk), (PERIOD + 96, chunk)]
        if is_mock():
            cases = cases[:1]
        written_to, timed = 0, None
        for start, real in cases:
            end = start + real
            for name, width, write, storage in (
                ("index keys", DIM, write_keys, index),
                ("latent rows", 576, write_latent, kvpe.storage),
            ):
                by_position = torch.randn(SEQ + PERIOD, width, generator=gen).to(torch.bfloat16)
                short = per_chip(mesh, rank_rows(by_position, start, slab), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                full = per_chip(mesh, rank_rows(by_position, start, cache_slab), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                rs.ensure(start)
                t0 = time.perf_counter()
                moved = rs.rows(short, "kv" if width == 576 else "index_k")
                ttnn.synchronize_device(mesh)
                eager_ms = 1e3 * (time.perf_counter() - t0)
                if is_mock():
                    write(moved, 0, start, end)
                    write(full, 1, start, end)
                    ttnn.synchronize_device(mesh)
                    logger.info(
                        f"HY4_SP re-striped {name} [{shape}]: compiled, the slab {tuple(moved.shape)} {moved.layout}"
                    )
                    continue
                # the slab against the host: the pass's positions hold their rows
                got = chips(moved)
                want_index = RS.index_host(start, SP, slab, cache_slab)
                gathered = rank_rows(by_position, start, slab)[::TP, 0].reshape(chunk, width)  # rank-major rows
                slab_ok = True
                for c in range(CHIPS):
                    pos = torch.tensor(
                        [rotated_chip_position(start, SP, cache_slab, c // TP, j) for j in range(cache_slab)]
                    )
                    mine = (pos >= start) & (pos < start + chunk)
                    want = gathered[want_index[c // TP]]
                    slab_ok &= bool(torch.equal(got[c].reshape(cache_slab, width)[mine].float(), want[mine].float()))
                    slab_ok &= bool(torch.equal(want[mine].float(), by_position[pos[mine]].float()))
                write(moved, 0, start, end)
                write(full, 1, start, end)
                ttnn.synchronize_device(mesh)
                slabs = read_chip_slabs(storage, mesh, stripe)  # [32, 2 slots, rows, row bytes]
                rows = [stripe.destripe(slabs[:, s], SEQ) for s in (0, 1)]
                lo, hi = start, min(-(-end // 32) * 32, start + chunk)

                def equal(a, b):  # (packed FP8 rows read back as floats hold NaN where the bytes say so)
                    if a.is_floating_point():
                        return bool(((a == b) | (a.isnan() & b.isnan())).all())
                    return bool(torch.equal(a, b))

                same = equal(rows[0][lo:hi], rows[1][lo:hi])
                nonzero = bool((rows[1][lo:hi] != 0).any())
                # outside the pass's rows neither call wrote: equal there too (both hold what earlier cases left)
                outside = equal(rows[0][:lo], rows[1][:lo]) and equal(rows[0][hi:], rows[1][hi:])
                if width == 576:  # (the packed rows decoded, against the values handed in: the FP8 pack's error)
                    back = kvpe.unpack_host(rows[0][lo:hi]).float()
                    want = by_position[lo:hi].float()
                    pcc = torch.corrcoef(torch.stack([back.flatten().double(), want.flatten().double()]))[0, 1].item()
                    logger.info(
                        f"HY4_SP re-striped {name} [{shape}] from {start}: rows [{lo}, {hi}) decoded against the values handed in: PCC {pcc:.6f}, read back as {rows[0].dtype}"
                    )
                written_to = max(written_to, hi)
                logger.info(
                    f"HY4_SP re-striped {name} [{shape}: pass of {chunk} rows from {start}, {real} real tokens]: the "
                    f"slab holds the pass's rows where its positions are {slab_ok}; cache rows [{lo}, {hi}) equal to a "
                    f"full-period writer call's, bit for bit: {same} (written: {nonzero}); rows outside equal: "
                    f"{outside}; the SP gather + row gather {eager_ms:.2f} ms eager (wall)"
                )
                assert slab_ok and same and nonzero and outside
                if timed is None and width == 576:  # the re-stripe as a trace of its own
                    hold = per_chip(mesh, rank_rows(by_position, start, slab), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                    trace_id, out = tracing.capture(mesh, lambda: rs.rows(hold, "kv"))
                    ttnn.synchronize_device(mesh)
                    timed = [tracing.replay_ms(mesh, trace_id, REPLAYS) for _ in range(3)]
                    ttnn.release_trace(mesh, trace_id)
                    logger.info(
                        f"HY4_SP re-stripe of the latent rows [{shape}] as a trace: {min(timed):.3f} ms a replay "
                        f"({REPLAYS} replays, one synchronize; rounds {[round(t, 3) for t in timed]})"
                    )
                    ttnn.deallocate(hold)
                    ttnn.deallocate(out)
                for x in (short, full, moved):
                    ttnn.deallocate(x)
    finally:
        clear_tt_ccl_cache()

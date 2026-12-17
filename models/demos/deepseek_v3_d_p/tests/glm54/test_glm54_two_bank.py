# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop pass-2 two-bank sparse MLA (A2-A6) with its window carried across chunks and user slots, on device.

Module level (``TtGlm54LoopMLA``, ``forward(attention=pass2_attention)``), as G2 builds it: two loop layers on one
8x4 torus-xy mesh, tier-1 MLA weights (``glm_random_mla_weights``, the draw ``glm54_tier1_weights`` makes; layer 2
owns an indexer here so pass 1 produces a second top-k set). Per chunk:

* pass 1: each layer is a full sparse layer writing its KVPE into its slot's pass-1 rows (bank A) and returning its
  top-k; the sets are copied into their own buffers, as G2 receives them (``tt.loop_handoff``);
* pass 2: each layer is a 'shared' pass-2 layer (no indexer) fed its group's set (``pass1_index_set``), reading bank A
  and writing its own KV only to the slot's window ring (two_bank.py), which carries the window to the slot's next
  chunk.

``test_two_bank_device`` runs a schedule of chunks of two user slots interleaved, and checks: pass 2 leaves every
slot's pass-1 rows byte-identical and the other slot's ring untouched; last-chunk pass 2 is deterministic; and, per
slot at the end, ``LoopPass2MLAReference`` run single-shot over the slot's whole prompt (on the device's bank A and
top-k sets) matches the chunked device output (``accuracy.BARS``: PCC >= 0.99 per chunk and over each SP shard's first W rows,
which read the previous shard's rows, with NRMSE, and the chunk output's fitted gain, which an output scaled by
four bf16 steps up or down must fail) and the ring's rows (PCC >= 0.998). The reference is chunk-invariant, so this is
chunked vs single-shot. ``test_two_bank_traced`` replays one captured pass-2 forward over the whole interleaved
schedule bit-identically to eager; ``test_two_bank_index_list`` checks the device index list row for row.
"""

import functools
import random
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import LoopPass2MLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import stage_config, stage_indexer_types
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check, pearson
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_mla_weights
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import num_full_indexer_layers
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import (
    RING_PERIOD_CHUNKS,
    WINDOW_FORMATS,
    TwoBankIndex,
    pass1_index_set,
    pass2_kv_cache_seq_len,
    ring_rows,
)
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache, striped_cache_to_host

CHUNK = 5120
MAX_POSITIONS = 3 * CHUNK  # pass-1 positions per slot
CAPACITY = MAX_POSITIONS + ring_rows(CHUNK)  # cache positions per slot: pass 1, then the window ring
RING_BASE = MAX_POSITIONS
LOOP_LAYERS = (1, 2)
NUM_SLOTS = 2
# Bars: accuracy.BARS["two_bank.*"]. The first W rows of a chunk read the carried window: device PCC >= 0.9989; a
# zeroed or misplaced carry <= 0.989 (test_window_check_catches_a_wrong_carry); the output bar stays for the chunk.
# Pass-2 output scale faults the output bar's gain must catch, up and down: four bf16 steps (3.1%). One step
# (1.0078125, the size a refactor's mutation control used) is logged too: it lies inside the device's own measured
# gain spread against the reference (accuracy.BARS["two_bank.output"]), so no per-chunk gain bar can catch it.
SCALE_FAULTS = (1.03125, 0.96875)
SCALE_REPORTED = 1.0078125
SENTINEL = 0xFFFFFFFF
RING_SENTINEL_BYTE = 0xFF  # every ring byte: NaN in bf16 and in the FP8 scales

# (slot, start, end) chunks in execution order; every chunk is a 5120-row slab, `end` its real tokens.
SCHEDULES = {
    # Slot 0: full chunks then a partial one (boundaries at 5120 and 10240; positions past the ring period 10240) whose
    # end 11999 is ragged (not a multiple of the 32-row tile): its last tile is part real rows, part padding.
    # Slot 1: a 96-token chunk, then chunks starting mid-slab (rotated layout, partial carry at 96).
    # Slot 1's last chunk (5216, 10336) starts at 5216 mod P and is a full chunk: its second ring copy is clipped.
    # Short windows and top-k are in it too: slot 1's 96-token chunk has every row < W, and every first chunk's rows
    # below index_topk have a short top-k.
    "two_slots": [(0, 0, 5120), (1, 0, 96), (0, 5120, 10240), (1, 96, 5216), (0, 10240, 11999), (1, 5216, 10336)],
}
FORMATS = list(WINDOW_FORMATS)


def ring_id(position: int, ring_base: int, chunk_global: int) -> int:
    """Cache row (natural position in the slot) holding pass 2's KV of ``position``: the test's host mirror of the ring
    ids the device computes (TwoBankIndex)."""
    period = RING_PERIOD_CHUNKS * chunk_global
    return ring_base + period + position % period


def _config(window_format: str, capacity: int = CAPACITY):
    """The tier-1 reduced stack with loop layers 1-2 both owning an indexer (two top-k sets)."""
    c = glm54_reduced_config(capacity)
    c.indexer_types = ["full"] * c.num_hidden_layers
    c.loop_window_format = window_format
    return c


def _pass2_config(config):
    return stage_config(config, (2,))  # G2's map: the loop layers shared


def _prompt(slot: int, layer: int, loop_pass: int, length: int) -> torch.Tensor:
    """A slot's input hidden states of one layer and pass over its whole prompt, natural order [1, length, D]."""
    g = torch.Generator().manual_seed(1000 * loop_pass + 100 * slot + layer)
    return torch.randn(1, length, glm_5_4_hf_config().hidden_size, generator=g).to(torch.bfloat16)


def _chunk_rows(slot, layer, loop_pass, start, end) -> torch.Tensor:
    """One chunk's rows of the slot's prompt, zero-padded to the slab [1, CHUNK, D]."""
    rows = torch.zeros(1, CHUNK, glm_5_4_hf_config().hidden_size, dtype=torch.bfloat16)
    rows[:, : end - start] = _prompt(slot, layer, loop_pass, end)[:, start:end]
    return rows


# --- host-only checks (no device) --------------------------------------------------------------------------------


def test_pass2_gather_reserves_the_dispatch_rows():
    """The pass-2 window enlarges the compact buffer beyond the pass-1 top-k rows."""
    mla = object.__new__(TtGlm54LoopMLA)
    mla.config = glm_5_4_hf_config()
    mla._has_indexer = mla.is_chunked = mla._dispatch_own_layer = True
    mla.kv_only = False
    mla.active_seq_len, mla.max_seq_len = CHUNK, 1064960
    mla.sp_axis, mla.sp_factor, mla.tp_factor = 0, 8, 4
    mla.sparse_kv_cache_format = WINDOW_FORMATS[mla.config.loop_window_format]
    mla._dispatch = object()
    mla._dispatch_geometry = dict(distinct_rows=160 * 2048)
    mla.tt_ccl = SimpleNamespace(get_layer_shared=lambda key, build: None)

    # Reservation happens in the base constructor, before the two-bank index is built.
    reserved = mla._sparse_kv_gather_rows()
    mla._build_two_bank_index()
    assert reserved == mla._pass2_dispatch_geometry["distinct_rows"] == 160 * (2048 + 128)


def test_pass1_index_set_maps_loop_layers_to_groups(expect_error):
    """GLM-5.4: pass-2 layers L26-53 reuse the 7 pass-1 sets in groups of 4 (full layers 26, 30, ..., 50)."""
    c = glm_5_4_hf_config()
    assert [pass1_index_set(c, L) for L in range(26, 54)] == [k for k in range(7) for _ in range(4)]
    assert set(stage_indexer_types(c, (2,))[26:54]) == {"shared"}
    with expect_error(ValueError, "outside the loop"):
        pass1_index_set(c, 25)


def ring_writes_model(start: int, end: int, ring_base: int = 0) -> list[tuple[int, int]]:
    """The ring-write contract (two_bank's module docstring), as the host oracle the simulations run: the chunk's
    [virtual start, virtual end) per copy, at ring_base + start mod P and P further, the second clipped at the ring end
    ring_base + 2P. The device computes the same writes (TwoBankIndex.ring_write_metadata); the device tests check
    their effect: ring rows vs the reference."""
    period = 2 * CHUNK
    first = ring_base + start % period
    return [(first, first + end - start), (first + period, min(first + period + end - start, ring_base + 2 * period))]


RING_SCHEDULES = {
    "aligned": [(0, 5120), (5120, 10240), (10240, 15360), (15360, 17000)],
    "start96": [(0, 96), (96, 5216), (5216, 9000), (9000, 14120), (14120, 19240)],
    "start4064": [(0, 4064), (4064, 9184), (9184, 14304), (14304, 19424), (19424, 20000)],
    "late": [(0, 5120), (5120, 10208), (10208, 15328)],  # start mod P = P - 32: the second copy ends at 2P + chunk - 32
}


@pytest.mark.parametrize("schedule", list(RING_SCHEDULES))
def test_ring_canonical_rows_hold_every_window_position(schedule):
    """Simulate a slot's ring writes (two copies per chunk): before each chunk's attention, the canonical row of every
    window position p - W + 1 .. p it reads holds that position, written by this or an earlier chunk; no write leaves
    the ring."""
    W = 128
    held = {}
    for start, end in RING_SCHEDULES[schedule]:
        for v, ve in ring_writes_model(start, end):
            assert ve <= ring_rows(CHUNK), f"chunk {start}: write [{v}, {ve}) leaves the ring"
            for k in range(ve - v):
                held[v + k] = start + k
        for p in range(start, end):
            for q in range(max(0, p - W + 1), p + 1):
                got = held.get(ring_id(q, 0, CHUNK))
                assert got == q, f"chunk {start}: position {q} reads ring row {ring_id(q, 0, CHUNK)} holding {got}"


def test_ring_survives_random_requests_and_slot_reuse():
    """Random request mixes on one slot (32-aligned partial chunks, ragged ends, a new request reusing the slot over
    the previous one's ring rows): every window position a chunk reads is at its canonical row and was written for
    this request, and no write leaves the 4-chunk ring."""
    W = 128
    rnd = random.Random(1)
    for _ in range(100):
        held = {}
        for request in range(rnd.randint(1, 3)):
            start, total = 0, 32 * rnd.randint(1, 4 * CHUNK // 32) + rnd.randint(0, 31)
            while start < total:
                end = start + min(rnd.choice([32 * rnd.randint(1, CHUNK // 32), CHUNK, CHUNK]), total - start)
                for v, ve in ring_writes_model(start, end):
                    assert v < ve <= ring_rows(CHUNK), f"write [{v}, {ve}) of chunk [{start}, {end})"
                    for k in range(ve - v):
                        held[v + k] = (request, start + k)
                for q in range(max(0, start - W + 1), end):
                    assert held.get(ring_id(q, 0, CHUNK)) == (request, q), f"request {request} chunk {start}: {q}"
                start = end


# Aligned, mid-block, boundary-chip and late starts; the last two at production magnitude: 1,039,360 = 203 x 5120 is the
# last chunk of a 1M-token request (fp32 device index math, exact below 2**24), aligned and mid-block.
INDEX_STARTS = [
    0, 32, 96, 160, 640 + 96, 3 * 640 + 608, 5120, 5120 + 96, 2 * 5120 + 7 * 640 + 32, 99840 + 4064,
    1039360, 1039360 + 3 * 640 + 608,
]  # fmt: skip


def expected_index_list(index, start: int, topk: torch.Tensor, query_rows: int, sp: int, tp: int) -> torch.Tensor:
    """Host index list of chip (s, t): per query row, its window's ring ids (positions >= 0, ascending), then its top-k,
    then sentinels; topk is [sp, tp, rows, k] with sentinel tails. [sp, tp, rows, W + k]."""
    W, width = index.window, index.width
    positions = rotated_chunk_positions(start, sp, index.chunk_local)
    out = torch.full((sp, tp, query_rows, width), SENTINEL, dtype=torch.int64)
    for s in range(sp):
        for t in range(tp):
            for r in range(query_rows):
                p = positions[s][t * query_rows + r]
                window = [ring_id(q, index.ring_base, index.chunk_global) for q in range(p - W + 1, p + 1) if q >= 0]
                if index.shared:
                    window = [
                        index.ring_base + (start % CHUNK + q - start) % (2 * CHUNK)
                        for q in range(max(0, p - W + 1), p + 1)
                    ]
                a = [v for v in topk[s, t, r].tolist() if v != SENTINEL]
                row = window + a
                out[s, t, r, : len(row)] = torch.tensor(row)
    return out


# --- device phase -----------------------------------------------------------------------------------------------


def _mesh_params():
    return [
        pytest.param(
            (8, 4),
            torus_xy_device_params(l1_small_size=GLM53Adapter.l1_small_size, trace_region_size=64 * 1024 * 1024),
            id="8x4-torus-xy",
        )
    ]


def _scalar(mesh_device, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(0)
def test_two_bank_index_list(mesh_device):
    """The device index list (ring ids of each query row's window from the chunk start on device, rotated layout,
    compaction) equals the host expectation from rotated_chunk_positions and ring_id, row for row, over aligned,
    mid-block, boundary-chip and late starts; the top-k keeps its own sentinel tails. Two top-k sets per start, both
    after one start_chunk: the window part and the permutation persist across a chunk's sets."""
    config = _config("scaled_fp8")
    sp, tp = tuple(mesh_device.shape)
    rows, topk = CHUNK // (sp * tp), config.index_topk
    index = TwoBankIndex(
        mesh_device,
        ring_base=RING_BASE,
        window=config.loop_window_size,
        chunk_global=CHUNK,
        query_rows=rows,
        topk=topk,
        sp_axis=SP_AXIS,
        tp_sequence_sharded=True,
    )
    g = torch.Generator().manual_seed(7)

    def random_set(start):
        # Causal like the indexer's: the row at position p has at most p + 1 valid entries, then sentinels.
        positions = rotated_chunk_positions(start, sp, index.chunk_local)
        p = torch.tensor([positions[s][t * rows + r] for s in range(sp) for t in range(tp) for r in range(rows)])
        sets = torch.randint(0, RING_BASE, (sp, tp, rows, topk), generator=g)
        valid = torch.randint(1, topk + 1, (sp, tp, rows, 1), generator=g)
        valid = torch.minimum(valid, (p + 1).view(sp, tp, rows, 1))
        sets[torch.arange(topk).view(1, 1, 1, -1).expand_as(sets) >= valid] = SENTINEL
        tt_sets = ttnn.from_torch(
            (sets - (sets >= 2**31).long() * 2**32).to(torch.int32),  # uint32 bits through int32
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, 1)),
        )
        return sets, tt_sets

    for start in INDEX_STARTS:
        topk_sets = [random_set(start), random_set(start)]
        index.start_chunk(_scalar(mesh_device, start), _scalar(mesh_device, start + CHUNK))
        for k, (sets, tt_sets) in enumerate(topk_sets):
            got = ttnn.to_torch(
                index.joint_list(tt_sets),
                mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=(sp, tp)),
            )
            got = got.to(torch.int64) & 0xFFFFFFFF
            expect = expected_index_list(index, start, sets, rows, sp, tp)
            bad = (got != expect).any(-1).nonzero()
            assert not len(bad), (
                f"start {start}, set {k}: {len(bad)} rows differ, first {bad[0].tolist()}: "
                f"{got[tuple(bad[0])][:140].tolist()} vs {expect[tuple(bad[0])][:140].tolist()}"
            )
        logger.info(f"index list at start {start}: all {sp * tp * rows} rows of {len(topk_sets)} sets match")


class _Stage:
    """Pass-1 and pass-2 ttMLA for the loop layers over one cache of NUM_SLOTS user slots, and host conversions."""

    def __init__(self, mesh_device, window_format: str, positions: int = MAX_POSITIONS):
        self.mesh = mesh_device
        self.capacity = pass2_kv_cache_seq_len(positions, CHUNK)
        self.config = _config(window_format, self.capacity)
        self.kv_format = WINDOW_FORMATS[window_format]
        self.shape = tuple(mesh_device.shape)
        topology = per_axis_topology(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
        self.weights = {L: glm_random_mla_weights(self.config, L, GLM54_SYNTHETIC_SEED) for L in LOOP_LAYERS}
        common = dict(
            seq_len=self.capacity,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            topology=topology,
            is_chunked=True,
            active_seq_len=CHUNK,
            slot_num=NUM_SLOTS,
            layer_num=len(LOOP_LAYERS),
            first_layer_idx=LOOP_LAYERS[0],
            sparse_kv_cache_format=self.kv_format,
        )
        self.pass1 = {L: ttMLA(self.config, self.weights[L], mesh_device, layer_idx=L, **common) for L in LOOP_LAYERS}
        p2 = _pass2_config(self.config)
        self.pass2 = {L: TtGlm54LoopMLA(p2, self.weights[L], mesh_device, layer_idx=L, **common) for L in LOOP_LAYERS}
        self.window = self.pass2[LOOP_LAYERS[0]]._window
        self.cache = init_mla_kv_cache(
            cache_format=self.kv_format,
            hf_config=self.config,
            mesh_device=mesh_device,
            seq_len=self.capacity,
            mesh_shape=list(self.shape),
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=len(LOOP_LAYERS),
            num_users=NUM_SLOTS,
            tp_axis=TP_AXIS,
        )
        self.index_cache = init_kvpe_cache(
            kvpe_cache_head_dim=self.config.index_head_dim,
            mesh_device=mesh_device,
            seq_len=self.capacity,
            mesh_shape=list(self.shape),
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=num_full_indexer_layers(self.config),
            num_users=NUM_SLOTS,
            dtype=ttnn.bfloat8_b,
            tp_axis=TP_AXIS,
        )
        self.rope = RotarySetup(self.config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
            self.capacity, CHUNK
        )
        self.shard_dims = [None, None]
        self.shard_dims[TP_AXIS], self.shard_dims[SP_AXIS] = -1, -2

    def device_order(self, start: int) -> torch.Tensor:
        """For each device chunk row (SP shard s, row i, in s-major order) its position minus start: the rotated
        layout a chunk at `start` has on device (rotated_chunk_positions)."""
        positions = rotated_chunk_positions(start, self.shape[SP_AXIS], CHUNK // self.shape[SP_AXIS])
        return torch.tensor(positions).flatten() - start

    def to_device(self, hidden: torch.Tensor, start: int) -> ttnn.Tensor:
        """Natural-order chunk rows [1, CHUNK, D] -> the device's rotated SP layout."""
        return ttnn.from_torch(
            hidden[:, self.device_order(start)].unsqueeze(0),
            device=self.mesh,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=self.shape, dims=self.shard_dims),
        )

    def output_to_torch(self, t: ttnn.Tensor, start: int) -> torch.Tensor:
        """Device chunk rows (rotated layout) -> natural order [1, CHUNK, D]."""
        dev = ttnn.to_torch(
            t, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, dims=self.shard_dims, mesh_shape=self.shape)
        ).to(torch.bfloat16)[0]
        out = torch.empty_like(dev)
        out[:, self.device_order(start)] = dev
        return out

    def per_chip(self, t: ttnn.Tensor) -> torch.Tensor:
        """[sp, tp, ...] host copy, one block per chip."""
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, dims=(0, 1), mesh_shape=self.shape))

    def cache_natural(self) -> torch.Tensor:
        """The whole KVPE cache, physical rows in natural position order [slots, layers, CAPACITY, row]."""
        flat = striped_cache_to_host(self.cache.storage, self.mesh, SP_AXIS)  # [slots*layers, CAPACITY, row]
        nat = torch.empty_like(flat)
        nat[:, blockcyclic_positions(self.shape[0] * self.shape[1], CHUNK, flat.shape[1])] = flat
        return nat.view(NUM_SLOTS, len(LOOP_LAYERS), self.capacity, -1)

    def history_rows(self):
        state = self.window
        raw = striped_cache_to_host(state.history, self.mesh, SP_AXIS).reshape(32, state.layout.history_rows, -1)
        if state.layout.local_history:
            # Compare all physical copies, even stale rows on other chips.
            return raw.reshape(32, NUM_SLOTS, len(LOOP_LAYERS), 128, -1).permute(1, 2, 0, 3, 4).flatten(2, 3)
        slices = []
        for slot in range(NUM_SLOTS):
            for layer in range(len(LOOP_LAYERS)):
                owner, base = state.layout.entry(slot, layer)
                slices.append(raw[owner, base : base + 128])
        return torch.stack(slices).view(NUM_SLOTS, len(LOOP_LAYERS), 128, -1)

    def persistent_cache(self):
        cache = self.cache_natural()
        if self.window:
            cache = torch.cat([cache, self.history_rows()], dim=2)
        return cache

    def workspace_chunk(self, start, end):
        flat = striped_cache_to_host(self.window.workspace, self.mesh, SP_AXIS)
        natural = torch.empty_like(flat)
        natural[:, blockcyclic_positions(32, CHUNK, 2 * CHUNK)] = flat
        return self.logical(natural[0, start % CHUNK : start % CHUNK + end - start])

    def history_input(self, data):
        h = self.window.history
        rows = ttnn.from_torch(
            data if h.dtype == ttnn.fp8_e4m3 else data.view(torch.bfloat16),
            device=self.mesh,
            dtype=ttnn.uint8 if h.dtype == ttnn.fp8_e4m3 else ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=2),
        )
        rows.update_tensor_topology(h.tensor_topology())
        return rows

    def reset_history(self, rows):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            self.window.history, rows, slot_idx=0, layer_idx=0, num_layers=1, kv_actual_global=0, cluster_axis=None
        )

    def fill_rings(self, byte: int) -> None:
        """Set every byte of every slot's window ring rows (the positions past bank A, every layer) to ``byte`` with
        the cache's own chunk write, one chunk at a time; bank A is not written. FP8 rows go as their bytes (UINT8), as
        the handoff sends them, so the fill is bit-exact in both formats: a host round trip through FP32, the only host
        path into an FP8 tensor, would rewrite 0xFF bytes (bank A's scale and RoPE fields included) as 0x7F."""
        storage = self.cache.storage
        assert storage.dtype in (ttnn.fp8_e4m3, ttnn.bfloat16), f"no byte fill for a {storage.dtype} cache"
        sp, tp = self.shape[SP_AXIS], self.shape[TP_AXIS]
        row_bytes = storage.shape[-1] * (1 if storage.dtype == ttnn.fp8_e4m3 else 2)
        if self.window:
            state = self.window
            rows = self.history_input(
                torch.full((1, 1, 32 * state.layout.history_rows, row_bytes), byte, dtype=torch.uint8)
            )
            self.reset_history(rows)
            ttnn.deallocate(rows)
            rows = self.history_input(torch.full((1, 1, CHUNK, row_bytes), byte, dtype=torch.uint8))
            for start in (0, CHUNK):
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    state.workspace,
                    rows,
                    slot_idx=0,
                    layer_idx=0,
                    num_layers=1,
                    kv_actual_global=start,
                    cluster_axis=None,
                )
            ttnn.deallocate(rows)
            return
        host = torch.full((1, 1, CHUNK // (sp * tp), row_bytes), byte, dtype=torch.uint8)
        rows = ttnn.from_torch(
            host if storage.dtype == ttnn.fp8_e4m3 else host.view(torch.bfloat16),
            device=self.mesh,
            dtype=ttnn.uint8 if storage.dtype == ttnn.fp8_e4m3 else ttnn.bfloat16,
            layout=storage.layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        # Every chip writes its own rows of the chunk, distributed like the cache's sequence dim (complete-mesh mode).
        rows.update_tensor_topology(storage.tensor_topology())
        ring_base = self.capacity - ring_rows(CHUNK)
        for slot in range(NUM_SLOTS):
            for layer in range(len(LOOP_LAYERS)):
                for start in range(ring_base, self.capacity, CHUNK):
                    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                        storage,
                        rows,
                        slot_idx=slot,
                        layer_idx=layer,
                        num_layers=len(LOOP_LAYERS),
                        kv_actual_global=start,
                        cluster_axis=None,
                    )
        ttnn.deallocate(rows)

    def logical(self, physical: torch.Tensor) -> torch.Tensor:
        """Physical cache rows [..., row] -> logical bf16 [..., 576]."""
        return self.cache.unpack_host(physical).to(torch.bfloat16)

    def indices(self, t: ttnn.Tensor, start: int) -> torch.Tensor:
        """A top-k set: chip (s, t) holds SP-shard rows t*rows..; -> natural row order [CHUNK, k] int64."""
        host = (self.per_chip(t).to(torch.int64) & 0xFFFFFFFF).reshape(CHUNK, -1)  # device row order
        out = torch.empty_like(host)
        out[self.device_order(start)] = host
        return out

    def pass1_chunk(self, slot: int, start: int, end: int) -> list[ttnn.Tensor]:
        """Pass 1 over the chunk: writes bank A, returns the loop's top-k sets (own copies, as G2 receives them)."""
        sets = []
        for L in LOOP_LAYERS:
            _, idx = self.pass1[L].forward(
                self.to_device(_chunk_rows(slot, L, 1, start, end), start),
                self.rope,
                self.cache,
                cache_layer_idx=LOOP_LAYERS.index(L),
                cache_user_id=slot,
                actual_start=start,
                actual_end=end,
                index_kv_cache=self.index_cache,
                return_indexer_indices=True,
            )
            sets.append(ttnn.clone(idx))
        return sets

    def pass2_forward(
        self, layer, slot, start, end, sets, hidden=None, metadata=None, *, consecutive=False, presend=False
    ):
        mla = self.pass2[layer]
        scheduled = consecutive and self.window is not None and self.window.lookahead
        # For the pre-send case the second layer reuses the first layer's top-k.
        index_set = 0 if presend else pass1_index_set(self.config, layer)
        return mla.forward(
            hidden if hidden is not None else self.to_device(_chunk_rows(slot, layer, 2, start, end), start),
            self.rope,
            self.cache,
            cache_layer_idx=LOOP_LAYERS.index(layer),
            cache_user_id=slot or 0,
            actual_start=None if metadata is not None else start,
            actual_end=None if metadata is not None else end,
            indexer_indices=sets[index_set],
            next_step=PresendStep(layer_offset=1) if presend and layer == LOOP_LAYERS[0] else None,
            metadata=metadata,
            attention=functools.partial(
                mla.pass2_attention,
                index_set=index_set,
                window_prepared=scheduled and layer == LOOP_LAYERS[1],
                prepare_next=scheduled and layer == LOOP_LAYERS[0],
            ),
        )


def _byte_rows(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("schedule", list(SCHEDULES))
@pytest.mark.parametrize("window_format", FORMATS)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(0)
def test_two_bank_device(mesh_device, window_format, schedule):
    """Run the interleaved schedule; per chunk: pass 2 leaves every slot's pass-1 rows and the other slot's ring
    byte-identical; at the last chunk: pass 2 is deterministic (check_determinism); per slot at the end: chunked device
    output and ring rows vs the single-shot reference on the device's bank A and top-k."""
    stage = _Stage(mesh_device, window_format)
    outputs = {(slot, L): [] for slot in range(NUM_SLOTS) for L in LOOP_LAYERS}
    # Ring rows of each chunk's positions, read right after the chunk (the ring keeps only the latest P positions).
    rings = {(slot, L): [] for slot in range(NUM_SLOTS) for L in LOOP_LAYERS}
    set_rows = {(slot, k): [] for slot in range(NUM_SLOTS) for k in range(len(LOOP_LAYERS))}
    for slot, start, end in SCHEDULES[schedule]:
        sets = stage.pass1_chunk(slot, start, end)
        for k, s in enumerate(sets):
            set_rows[(slot, k)].append(stage.indices(s, start)[: end - start])
        before = stage.persistent_cache()
        # Replaying the final chunk requires its original prefix, since a
        # single history retains only the latest version.
        if stage.window and (slot, start, end) == SCHEDULES[schedule][-1]:
            prefix = stage.history_input(
                _byte_rows(striped_cache_to_host(stage.window.history, stage.mesh, SP_AXIS)).unsqueeze(1)
            )
        for L in LOOP_LAYERS:
            out = stage.output_to_torch(stage.pass2_forward(L, slot, start, end, sets, consecutive=True), start)
            outputs[(slot, L)].append(out[:, : end - start])
            if stage.window:
                rings[(slot, L)].append(stage.workspace_chunk(start, end))
        ttnn.synchronize_device(mesh_device)
        after = stage.persistent_cache()
        changed = (_byte_rows(after) != _byte_rows(before)).any(-1)  # [slots, layers, CAPACITY]
        assert not changed[:, :, :RING_BASE].any(), (
            f"slot {slot} chunk {start}: pass 2 changed pass-1 rows (bank A): "
            f"{changed[:, :, :RING_BASE].nonzero()[:4].tolist()}"
        )
        assert not changed[1 - slot].any(), f"slot {slot} chunk {start}: pass 2 changed the other slot's ring"
        for L in LOOP_LAYERS:
            cache = after[slot, LOOP_LAYERS.index(L)]
            if stage.window:
                q = torch.arange(max(0, end - 128), end)
                offsets = q % 128
                if stage.window.layout.local_history:
                    offsets += (q // 160 % 32) * 128
                saved = stage.logical(cache[RING_BASE + offsets])
                assert torch.equal(saved, torch.cat(rings[(slot, L)])[-len(q) :])
            else:
                rings[(slot, L)].append(stage.logical(cache[[ring_id(q, RING_BASE, CHUNK) for q in range(start, end)]]))
        for t in sets:
            ttnn.deallocate(t)
    _check_last_chunk_determinism(stage, SCHEDULES[schedule][-1], prefix if stage.window else None)
    final = stage.cache_natural()
    cases = []
    for slot in range(NUM_SLOTS):
        chunks = [(s, e) for sl, s, e in SCHEDULES[schedule] if sl == slot]
        total = chunks[-1][1]
        for L in LOOP_LAYERS:
            cache = final[slot, LOOP_LAYERS.index(L)]
            cases.append(
                dict(
                    case=f"{window_format} {schedule} slot {slot}",
                    layer=L,
                    slot=slot,
                    chunks=chunks,
                    out=torch.cat(outputs[(slot, L)], dim=1),
                    ring=torch.cat(rings[(slot, L)], dim=0),
                    bank_a=stage.logical(cache[:total]),
                    indices=torch.cat(set_rows[(slot, pass1_index_set(stage.config, L))], dim=0).view(1, 1, total, -1),
                )
            )
    config = _config(window_format)
    for c in cases:
        _check_vs_single_shot(config, **c)


def _check_last_chunk_determinism(stage, chunk, prefix=None):
    """Both pass-2 layers of the schedule's last chunk, in order, on the metadata path with persistent inputs so the
    step can be traced: repeated eager runs, trace replays and replay vs eager bit-identical (check_determinism). Pass 1
    rewrites the chunk's bank-A rows and the repeats its ring rows with the same values, so the state the single-shot
    check reads afterwards is unchanged."""
    slot, start, end = chunk
    sets = stage.pass1_chunk(slot, start, end)
    metadata = [_scalar(stage.mesh, v) for v in (slot, start, end)]
    hidden = {L: stage.to_device(_chunk_rows(slot, L, 2, start, end), start) for L in LOOP_LAYERS}

    def step():
        if prefix is not None:
            stage.reset_history(prefix)
        return [
            stage.pass2_forward(L, None, None, None, sets, hidden[L], metadata, consecutive=True) for L in LOOP_LAYERS
        ]

    def attach(controller):
        for mla in stage.pass2.values():
            mla.set_trace_controller(controller)

    failure = check_determinism(
        stage.mesh, step, lambda: TracedStep(stage.mesh, step, attach=attach, detach=lambda: attach(None))
    )
    for t in sets + metadata + list(hidden.values()):
        ttnn.deallocate(t)
    assert failure is None, f"slot {slot} chunk {start}: pass 2 is not deterministic: {failure}"


def _windows(n: int, window: int) -> list[slice]:
    """The first `window` rows from each SP shard start of a chunk of n rows, offset 0 included: the chunk's own first
    rows read the window carried from the previous chunk, each later shard's first rows read the previous shard's."""
    shard = CHUNK // 8
    return [slice(s, min(s + window, n)) for s in range(0, n, shard)]


def _window_failures(got, exp, window) -> list[str]:
    """Windows under their bar: the chunk start's (the carry readers) under two_bank.carry_window, SP shard starts'
    under two_bank.shard_window."""
    failures = []
    for k, rows in enumerate(_windows(got.shape[1], window)):
        where = "the chunk start" if k == 0 else f"SP shard {k}"
        bar = BARS["two_bank.carry_window" if k == 0 else "two_bank.shard_window"]
        metrics, fails = check(f"{where}: first {window} rows", exp[:, rows], got[:, rows], bar)
        logger.debug(f"{where}: first {window} rows {metrics}")
        failures += fails
    return failures


def _check_vs_single_shot(config, case, layer, slot, chunks, *, out, ring, bank_a, indices):
    """LoopPass2MLAReference single-shot over the slot's prompt (positions 0 .. end of its last chunk) on the device's
    bank A and top-k vs the chunked device output, per chunk (two_bank.output, which gates the fitted gain) and over the
    first W rows from each SP shard start (``_windows``: the carry readers and the halo readers), and vs the ring's
    rows of every position, each read right after its chunk. Control: the device output scaled by each of
    SCALE_FAULTS must fail the output bar."""
    window, total = config.loop_window_size, chunks[-1][1]
    mla_ref = SparseMLAReference(config, glm_random_mla_weights(config, layer, GLM54_SYNTHETIC_SEED), seq_len=CAPACITY)
    ref = LoopPass2MLAReference(mla_ref, window=window, latent_dim=config.kv_lora_rank).forward(
        _prompt(slot, layer, 2, total), kvpe_a=bank_a, indices_a=indices, actual_start=0
    )
    ring_metrics, ring_failures = check(f"L{layer} ring rows", ref.kvpe, ring, BARS["two_bank.ring"])
    logger.info(f"[{case}] L{layer}: ring rows {ring_metrics} over {total} positions")
    for start, end in chunks:
        got, exp = out[:, start:end], ref.output[:, start:end]
        metrics, failures = check(f"L{layer} chunk {start} output", exp, got, BARS["two_bank.output"])
        windows = [pearson(exp[:, rows], got[:, rows]) for rows in _windows(got.shape[1], window)]
        logger.info(
            f"[{case}] L{layer} chunk {start}-{end}: output {metrics}, chunk-start window PCC {windows[0]:.5f}, "
            f"shard-start window PCC min {min(windows):.5f}"
        )
        # The windows first: a chunk's first rows read the carry, a shard's first rows the previous shard's rows.
        window_failures = _window_failures(got, exp, window)
        assert not window_failures, f"L{layer} chunk {start}: {window_failures}"
        assert not failures, failures
        for factor in (SCALE_REPORTED, *SCALE_FAULTS):
            scaled_metrics, scaled = check("scaled output", exp, got * factor, BARS["two_bank.output"])
            logger.info(f"[{case}] L{layer} chunk {start}: control output x{factor}: {scaled_metrics}, {scaled}")
            assert scaled or factor not in SCALE_FAULTS, f"L{layer} chunk {start}: the output x{factor} passes its bar"
    assert not ring_failures, ring_failures


def test_window_check_catches_a_wrong_carry():
    """Control (CPU only): the chunk-start window check that certifies the carry fails when the carry is wrong.
    The reference runs chunk 2 of a prompt with a zeroed carry, and with the carry of the wrong positions (0..W-2, as a
    misplaced ring row read would give), against the same reference run single-shot; the correct carry passes."""
    config = _config("scaled_fp8")
    W, n = config.loop_window_size, CHUNK + 1024
    mla_ref = SparseMLAReference(config, glm_random_mla_weights(config, 1, GLM54_SYNTHETIC_SEED), seq_len=CAPACITY)
    _, bank_a = mla_ref.absorbed_query_and_kvpe(_prompt(0, 1, 1, n))  # pass-1 KVPE of the prompt
    topk = torch.full((1, 1, n, config.index_topk), SENTINEL, dtype=torch.int64)
    for p in range(n):  # the latest causal positions: a deterministic stand-in for pass-1 top-k
        k = min(p + 1, config.index_topk)
        topk[0, 0, p, :k] = torch.arange(p + 1 - k, p + 1)
    ref = LoopPass2MLAReference(mla_ref, window=W, latent_dim=config.kv_lora_rank)
    hidden = _prompt(0, 1, 2, n)
    single = ref.forward(hidden, kvpe_a=bank_a, indices_a=topk, actual_start=0)
    first = ref.forward(hidden[:, :CHUNK], kvpe_a=bank_a, indices_a=topk[..., :CHUNK, :], actual_start=0)

    def chunk2(carry):
        out = ref.forward(
            hidden[:, CHUNK:], kvpe_a=bank_a, indices_a=topk[..., CHUNK:, :], actual_start=CHUNK, window_carry=carry
        )
        return _window_failures(out.output, single.output[:, CHUNK:], W)

    assert not chunk2(first.window_carry), "the correct carry must pass"
    for name, carry in (("zeroed", torch.zeros_like(first.window_carry)), ("misplaced", first.kvpe[: W - 1])):
        failures = chunk2(carry)
        logger.info(f"{name} carry: {failures}")
        assert failures and failures[0].startswith("the chunk start"), f"{name} carry passes the window check"


@pytest.mark.parametrize("window_format", FORMATS)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(0)
def test_two_bank_traced(mesh_device, window_format):
    """One pass-2 forward captured at the first chunk replays bit-identically to eager (metadata path) over the whole
    interleaved two-slot schedule: ring writes, index list, dispatch slot and plan start all follow the metadata. Eager
    and traced passes run the same schedule from the same state (pass 1 rewrites bank A identically and every chunk
    rewrites the ring rows it reads before the next chunk of its slot), so every output matches and, after the last
    chunk, the whole cache (both slots' bank A and window rings) equals the cache the eager pass left. Both passes start
    with every ring row set to a sentinel (NaN bytes), so a replay that skips a ring write leaves the sentinel and
    differs from eager, and a row that reads a ring row its chunk did not write turns NaN and fails the comparison."""
    _check_two_bank_trace(mesh_device, window_format, presend=False)


@pytest.mark.parametrize("window_format", FORMATS)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops are Blackhole-only")
@pytest.mark.timeout(600)
def test_three_way_traced(mesh_device, window_format, monkeypatch):
    """Replay SDPA, bank A dispatch and chip-local history on disjoint workers."""
    monkeypatch.setenv("TT_GLM54_WINDOW_SDPA_HISTORY", "0")
    for flag in (
        "EXPERIMENTAL_SHARED_WINDOW",
        "WINDOW_LOCAL_HISTORY",
        "WINDOW_FUSE",
        "WINDOW_OVERLAP",
        "WINDOW_THREE_WAY",
    ):
        monkeypatch.setenv("TT_GLM54_" + flag, "1")
    _check_two_bank_trace(mesh_device, window_format, presend=True)


@pytest.mark.parametrize("window_format", FORMATS)
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops are Blackhole-only")
@pytest.mark.timeout(600)
def test_sdpa_history_traced(mesh_device, window_format, monkeypatch):
    """Replay the combined program against the separate eager pair, including the receiving layer."""
    monkeypatch.setenv("TT_GLM54_WINDOW_THREE_WAY", "0")
    for flag in (
        "EXPERIMENTAL_SHARED_WINDOW",
        "WINDOW_LOCAL_HISTORY",
        "WINDOW_FUSE",
        "WINDOW_OVERLAP",
        "WINDOW_SDPA_HISTORY",
    ):
        monkeypatch.setenv("TT_GLM54_" + flag, "1")
    joint = ttnn.experimental.sparse_sdpa_with_history
    layers = []

    def record(*args, **kwargs):
        layers.append(kwargs["layer"])
        return joint(*args, **kwargs)

    monkeypatch.setattr(ttnn.experimental, "sparse_sdpa_with_history", record)
    _check_two_bank_trace(mesh_device, window_format, presend=True, joint=True)
    assert layers == [0, 0]  # compile and capture, only on the sending layer


def _check_two_bank_trace(mesh_device, window_format, *, presend: bool, joint: bool = False) -> None:
    stage = _Stage(mesh_device, window_format)
    if presend:
        sender = stage.pass2[LOOP_LAYERS[0]]
        if joint:
            # Eager reference uses the same buffers with the existing two-op path.
            joint_manager = sender._sdpa_history_manager
            assert joint_manager is not None and joint_manager != sender._dispatch_prefetch_manager
            sender._sdpa_history_manager = None
        else:
            assert sender._history_core == ttnn.CoreCoord(8, 9)
            assert sender._three_way_manager != sender._dispatch_prefetch_manager
        sender._dispatch.presend = True
    # Keep the standalone capture for the ring and serial paths. Capture
    # the producer and its actual consumer together for a scheduled window.
    paired = stage.window is not None and stage.window.lookahead
    layers = LOOP_LAYERS if paired else LOOP_LAYERS[:1]
    schedule = SCHEDULES["two_slots"]

    def inputs(slot, start, end):
        return [stage.to_device(_chunk_rows(slot, layer, 2, start, end), start) for layer in layers]

    def forward(sets, hidden, metadata):
        return [
            stage.pass2_forward(layer, None, None, None, sets, x, metadata, consecutive=paired, presend=presend)
            for layer, x in zip(layers, hidden, strict=True)
        ]

    def attach(controller):
        for mla in stage.pass2.values():
            mla.set_trace_controller(controller)

    stage.fill_rings(RING_SENTINEL_BYTE)
    eager = []
    for slot, start, end in schedule:
        sets = stage.pass1_chunk(slot, start, end)
        metadata = [_scalar(mesh_device, v) for v in (slot, start, end)]
        outputs = forward(sets, inputs(slot, start, end), metadata)
        eager.append([stage.output_to_torch(t, start) for t in outputs])
    ttnn.synchronize_device(mesh_device)
    eager_cache = _byte_rows(stage.persistent_cache())
    ring = torch.arange(eager_cache.shape[2]) >= RING_BASE
    assert (eager_cache[:, :, ring] != RING_SENTINEL_BYTE).any(), "the eager schedule wrote no ring row"
    if joint:
        sender._sdpa_history_manager = joint_manager
    # Persistent inputs the capture reads; their contents change between replays.
    slot0, start0, end0 = schedule[0]
    p_meta = [_scalar(mesh_device, v) for v in (slot0, start0, end0)]
    p_hidden = inputs(slot0, start0, end0)
    p_sets = [ttnn.clone(s) for s in stage.pass1_chunk(slot0, start0, end0)]
    with TracedStep(
        mesh_device, lambda: forward(p_sets, p_hidden, p_meta), attach=attach, detach=lambda: attach(None)
    ) as trace:
        if presend:
            before = sender._dispatch.dispatches.copy()
        trace.capture()
        if presend:
            # TracedStep runs once for compilation and once for capture.
            assert (sender._dispatch.dispatches - before) == {"ALL": 2, "PREFIX": 2, "REST": 2}
        stage.fill_rings(RING_SENTINEL_BYTE)
        filled = _byte_rows(stage.persistent_cache())
        assert (filled[:, :, ring] == RING_SENTINEL_BYTE).all(), "the ring rows were not reset to the sentinel"
        assert torch.equal(filled[:, :, ~ring], eager_cache[:, :, ~ring]), "resetting the rings changed bank A"
        for k, (slot, start, end) in enumerate(schedule):
            for src, dst in zip(stage.pass1_chunk(slot, start, end), p_sets, strict=True):
                ttnn.copy(src, dst)
            for dst, v in zip(p_meta, (slot, start, end), strict=True):
                ttnn.copy(_scalar(mesh_device, v), dst)
            for src, dst in zip(inputs(slot, start, end), p_hidden, strict=True):
                ttnn.copy(src, dst)
            trace.replay()
            for layer, out, expected in zip(layers, trace.output, eager[k], strict=True):
                got = stage.output_to_torch(out, start)
                assert torch.equal(got, expected), f"L{layer} traced slot {slot} chunk {start} differs from eager"
            logger.info(f"[{window_format}] traced replay slot {slot} chunk {start}-{end}: bit-identical to eager")
        traced_cache = _byte_rows(stage.persistent_cache())
        differ = (traced_cache != eager_cache).any(-1)  # [slots, layers, CAPACITY]
        assert (
            not differ.any()
        ), f"cache rows after the traced schedule differ from eager: {differ.nonzero()[:4].tolist()}"


@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(0)
def test_two_bank_presend_matches_inline_dispatch(mesh_device):
    """Pass-2 pre-send: a layer whose successor reuses its top-k set sends the successor's bank-A rows beside its own
    attention into the compact buffer it does not read, and the successor receives only its ring rows. The successor's
    output is bit-identical to sending every row in line, the pre-sending layer's within its bar
    (BARS["two_bank.presend_vs_inline"]); the dispatches split as PREFIX + REST exactly where expected."""
    stage = _Stage(mesh_device, "scaled_fp8")
    planner = stage.pass2[LOOP_LAYERS[0]]._dispatch
    schedule = SCHEDULES["two_slots"]

    def run(presend: bool):
        planner.presend = presend
        before = dict(planner.dispatches)
        outs = []
        for slot, start, end in schedule:
            sets = stage.pass1_chunk(slot, start, end)
            for L, next_step in zip(LOOP_LAYERS, (PresendStep(layer_offset=1), None)):
                out = stage.pass2[L].forward(
                    stage.to_device(_chunk_rows(slot, L, 2, start, end), start),
                    stage.rope,
                    stage.cache,
                    cache_layer_idx=LOOP_LAYERS.index(L),
                    cache_user_id=slot,
                    actual_start=start,
                    actual_end=end,
                    indexer_indices=sets[0],  # both layers on the first layer's set: the second is its follower
                    next_step=next_step,
                    attention=functools.partial(
                        stage.pass2[L].pass2_attention,
                        index_set=0,
                        prepare_next=bool(stage.window and stage.window.lookahead and next_step),
                        window_prepared=bool(stage.window and stage.window.lookahead and not next_step),
                    ),
                )
                outs.append(stage.output_to_torch(out, start))
            for t in sets:
                ttnn.deallocate(t)
        ttnn.synchronize_device(mesh_device)
        return outs, {k: planner.dispatches[k] - before.get(k, 0) for k in ("ALL", "PREFIX", "REST")}

    present, presend_sends = run(True)
    inline, inline_sends = run(False)
    planner.presend = True
    n = len(schedule)
    assert presend_sends == {"ALL": n, "PREFIX": n, "REST": n}, presend_sends
    assert inline_sends == {"ALL": 2 * n, "PREFIX": 0, "REST": 0}, inline_sends
    # The successor reads the pre-sent + rest rows on the full grid: exactly what an in-line dispatch gives it.
    # The pre-sending layer's sparse_sdpa runs on the attention sub-device beside the dispatch, whose core count changes
    # its split-K plan (sparse_sdpa_program_factory), so its output is close but not bit-equal (as pass 1's pre-send).
    for k, (a, b) in enumerate(zip(present, inline)):
        layer = LOOP_LAYERS[k % 2]
        metrics, failures = check(f"pass-2 output {k} of L{layer}", b, a, BARS["two_bank.presend_vs_inline"])
        diff = (a.float() - b.float()).abs().max().item()
        logger.info(f"[presend] output {k} (L{layer}): {metrics} max|diff| {diff:.3e} equal {torch.equal(a, b)}")
        if layer == LOOP_LAYERS[1]:
            assert torch.equal(
                a, b
            ), f"pass-2 output {k} of the pre-sent layer L{layer} differs from the in-line dispatch"
        else:
            assert not failures, failures

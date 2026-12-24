# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 two-bank sparse MLA on two loop layers of an 8x4 torus.

Pass 1 fills bank A and produces two top-k sets, one per indexer. Pass 2 consumes the
copied sets as G2 would, writes active KV and saves the last 128 rows per layer and slot.

Interleaving two slots checks that pass 2 preserves bank A and the other slot's saved KV.
Compare chunked outputs and active KV with a single-shot LoopPass2MLAReference using
the device's bank A and top-k sets. Check shard boundaries separately where attention
crosses into the previous shard. See accuracy.BARS for thresholds.
The last chunk must be deterministic and traced replay must match eager execution exactly.
For scaled FP8, compare pass-1 positional and index keys and top-k recall against independent CPU projections
at the same query tiles on the text and media schedules.
"""

import functools
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.common.prefill.long_context_accuracy.topk_selection import topk_hits, topk_recall
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.utils import apply_rotary_emb, fp8_index_cpu
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import LoopPass2MLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import MediaSpan, frequencies, position_ids
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import stage_config, stage_indexer_types
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check, pearson
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import (
    CHUNK,
    MAX_POSITIONS,
    cache_bytes,
    replicated_uint32_scalar,
    reset_rows,
    upload_rows,
    window_config,
    window_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_mla_weights
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import sp_tp_rows
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tests.sparse_mla.indexer_accuracy import measure_index_keys
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import ChunkRotaryTables, MediaGrid, MediaPositions
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS, TwoBankIndex, pass1_index_set
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import rotate_index_keys
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache, striped_cache_to_host
from tt_py_test_utils_common.measure.accuracy import assert_equal, measure_accuracy
from tt_py_test_utils_common.measure.determinism import check_determinism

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
SAVED_KV_SENTINEL_BYTE = 0xFF  # each saved KV byte: NaN in bf16 and in the FP8 scales

# (slot, start, end) chunks in execution order; every chunk is a 5120-row slab, `end` its real tokens.
MEDIA = MediaGrid(CHUNK - 96, 16, 24)
SCHEDULES = {
    # Slot 0 splits a 16x24 grid across the boundary. Slot 1 is a fresh text request.
    "media": [(0, 0, CHUNK), (1, 0, CHUNK), (0, CHUNK, CHUNK + 2048)],
    # Slot 0: full chunks then a partial one (boundaries at 5120 and 10240; positions past the active buffer span 10240) whose
    # end 11999 is ragged (not a multiple of the 32-row tile): its last tile is part real rows, part padding.
    # Slot 1: a 96-token chunk, then chunks starting mid-slab (rotated layout, partial carry at 96).
    # Short windows and top-k are in it too: slot 1's 96-token chunk has every row < W, and every first chunk's rows
    # below index_topk have a short top-k.
    "two_slots": [(0, 0, 5120), (1, 0, 96), (0, 5120, 10240), (1, 96, 5216), (0, 10240, 11999), (1, 5216, 10336)],
}
FORMATS = list(WINDOW_FORMATS)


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


# Aligned, mid-block, boundary-chip and late starts; the last two at production magnitude: 1,039,360 = 203 x 5120 is the
# last chunk of a 1M-token request at aligned and mid-block offsets.
INDEX_STARTS = [
    0, 32, 96, 160, 4064, 9184, 10208, 640 + 96, 3 * 640 + 608, 5120, 5120 + 96, 2 * 5120 + 7 * 640 + 32, 99840 + 4064,
    1039360, 1039360 + 3 * 640 + 608,
]  # fmt: skip


def expected_index_list(index, start: int, topk: torch.Tensor, query_rows: int, sp: int, tp: int) -> torch.Tensor:
    """Host index list of chip (s, t): per query row, its window's sliding window cache indices (positions >= 0, ascending), then its top-k,
    then sentinels; topk is [sp, tp, rows, k] with sentinel tails. [sp, tp, rows, W + k]."""
    W, width = index.window, index.width
    positions = rotated_chunk_positions(start, sp, index.chunk_local)
    out = torch.full((sp, tp, query_rows, width), SENTINEL, dtype=torch.int64)
    for s in range(sp):
        for t in range(tp):
            for r in range(query_rows):
                p = positions[s][t * query_rows + r]
                window = [
                    index.active_kv_base + (start % CHUNK + q - start) % (2 * CHUNK)
                    for q in range(max(0, p - W + 1), p + 1)
                ]
                a = [v for v in topk[s, t, r].tolist() if v != SENTINEL]
                row = window + a
                out[s, t, r, : len(row)] = torch.tensor(row)
    return out


# --- device phase -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(0)
def test_two_bank_index_list(mesh_device):
    """The device index list (sliding window cache indices of each query row's window from the chunk start on device, rotated layout,
    compaction) equals the host expectation from rotated_chunk_positions and sliding window offsets, row for row, over aligned,
    mid-block, boundary-chip and late starts; the top-k keeps its own sentinel tails. Two top-k sets per start, both
    after one start_chunk: window IDs and valid lengths persist across a chunk's sets."""
    config = window_config("scaled_fp8")
    sp, tp = tuple(mesh_device.shape)
    rows, topk = CHUNK // (sp * tp), config.index_topk
    index = TwoBankIndex(
        mesh_device,
        active_kv_base=MAX_POSITIONS,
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
        sets = torch.randint(0, MAX_POSITIONS, (sp, tp, rows, topk), generator=g)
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
        index.start_chunk(
            replicated_uint32_scalar(mesh_device, start), replicated_uint32_scalar(mesh_device, start + CHUNK)
        )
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


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
def test_two_bank_index_replays_partial_chunks(mesh_device):
    """One capture must recompute early compaction, rotated history and padded IDs from the current bounds."""
    sp, tp = tuple(mesh_device.shape)
    rows, window, k = CHUNK // (sp * tp), 128, 128
    index = TwoBankIndex(
        mesh_device,
        active_kv_base=MAX_POSITIONS,
        window=window,
        chunk_global=CHUNK,
        query_rows=rows,
        topk=k,
        sp_axis=SP_AXIS,
        tp_sequence_sharded=True,
    )
    start, end = [replicated_uint32_scalar(mesh_device, x) for x in (0, CHUNK)]

    def replicated_topk(counts):
        col = torch.arange(k, dtype=torch.int32)
        host = torch.where(col < counts, col, -1)
        return ttnn.from_torch(
            host,
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    topk = replicated_topk(torch.ones(1, 1, rows, 1))

    def step():
        index.start_chunk(start, end)
        return index.joint_list(topk)

    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=(sp, tp))
    with TracedStep(mesh_device, step) as traced:
        traced.capture()
        for s, length in [(0, 1), (32, 95), (CHUNK - 32, 129), (CHUNK, 33), (CHUNK + 96, CHUNK), (0, CHUNK)]:
            for dst, value in zip((start, end), (s, s + length), strict=True):
                ttnn.copy(replicated_uint32_scalar(mesh_device, value), dst)
            positions = torch.tensor(rotated_chunk_positions(s, sp, index.chunk_local)).reshape(sp, tp, rows, 1)
            # Maximal causal prefix common to all chips. At s=0 this exercises 126, 127 and 128.
            counts = (positions.amin((0, 1), keepdim=True) + 1).clamp(max=min(k, s + length))
            ttnn.copy(replicated_topk(counts), topk)
            traced.replay()
            assert traced.output.tensor_topology() == index._window_rows.tensor_topology()
            got = ttnn.to_torch(traced.output, mesh_composer=composer).to(torch.int64) & SENTINEL
            valid = (positions + 1).clamp(max=window)
            col = torch.arange(window + k)
            keys = (positions + 1 - valid + col).clamp(max=s + length - 1)
            ids = MAX_POSITIONS + (s % CHUNK + keys - s) % (2 * CHUNK)
            expected = torch.where(col < valid, ids, torch.where(col - valid < counts, col - valid, SENTINEL))
            assert torch.equal(got, expected), (s, length, (got != expected).nonzero()[:4])


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
def test_two_bank_index_validation(mesh_device, expect_error):
    """Reject stale writer state and malformed native calls before allocating index rows."""
    sp, tp = tuple(mesh_device.shape)
    rows = CHUNK // (sp * tp)
    index = TwoBankIndex(
        mesh_device,
        active_kv_base=MAX_POSITIONS,
        window=128,
        chunk_global=CHUNK,
        query_rows=rows,
        topk=128,
        sp_axis=SP_AXIS,
        tp_sequence_sharded=True,
    )
    metadata = [replicated_uint32_scalar(mesh_device, x) for x in (0, 0, CHUNK)]
    writer = index.writer_for_chunk(metadata, first=True)
    assert index.writer_for_chunk(metadata, first=False) is writer
    with expect_error(ValueError, "metadata changed"):
        index.writer_for_chunk([*metadata[:2], metadata[1]], first=False)
    with expect_error(RuntimeError, "Expected .*aligned k"):
        ttnn.experimental.build_two_bank_indices(index._window_rows, ttnn.reshape(metadata[0], (1, 1)))
    with expect_error(RuntimeError, "Invalid query row count"):
        ttnn.experimental.prepare_two_bank_window(
            *metadata[1:], index._offsets, rows=0, chunk=CHUNK, local=index.chunk_local, base=MAX_POSITIONS
        )
    with expect_error(RuntimeError, "Expected scalar bounds"):
        index.start_chunk(index._offsets, metadata[2])
    with expect_error(ValueError, "needs the first layer"):
        index.writer_for_chunk(metadata, first=False)


class _Stage:
    """Pass-1 and pass-2 ttMLA for the loop layers over one cache of NUM_SLOTS user slots, and host conversions."""

    def __init__(self, mesh_device, window_format: str, positions: int = MAX_POSITIONS):
        self.mesh = mesh_device
        self.capacity = positions
        self.config = window_config(window_format, self.capacity)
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
        self.window = SlidingWindowCache(self.pass1[LOOP_LAYERS[0]])
        self.pass2 = {
            L: TtGlm54LoopMLA(
                p2, self.weights[L], mesh_device, layer_idx=L, get_sliding_window_cache=lambda _: self.window, **common
            )
            for L in LOOP_LAYERS
        }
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
        # Both local loop layers own a full indexer. The two non-loop layers have no slots on this stage.
        self.index_cache = init_kvpe_cache(
            kvpe_cache_head_dim=self.config.index_head_dim,
            mesh_device=mesh_device,
            seq_len=self.capacity,
            mesh_shape=list(self.shape),
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=len(LOOP_LAYERS),
            num_users=NUM_SLOTS,
            dtype=ttnn.bfloat8_b,
            tp_axis=TP_AXIS,
        )
        self.rope_setup = RotarySetup(self.config, mesh_device, sp_axis=SP_AXIS, is_balanced=False)
        self.rope = self.rope_setup.get_rope_tensors_indexed(self.capacity, CHUNK)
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
        dev = sp_tp_rows(self.mesh, t, SP_AXIS, CHUNK).unsqueeze(0)
        out = torch.empty_like(dev)
        out[:, self.device_order(start)] = dev
        return out

    def per_chip(self, t: ttnn.Tensor) -> torch.Tensor:
        """[sp, tp, ...] host copy, one block per chip."""
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, dims=(0, 1), mesh_shape=self.shape))

    def cache_natural(self, storage: ttnn.Tensor | None = None) -> torch.Tensor:
        """Physical cache rows in natural position order [slots, layers, MAX_POSITIONS, row]."""
        flat = striped_cache_to_host(
            self.cache.storage if storage is None else storage, self.mesh, SP_AXIS
        )  # [slots*layers, MAX_POSITIONS, row]
        nat = torch.empty_like(flat)
        nat[:, blockcyclic_positions(self.shape[0] * self.shape[1], CHUNK, flat.shape[1])] = flat
        return nat.view(NUM_SLOTS, len(LOOP_LAYERS), self.capacity, -1)

    def saved_rows(self):
        state = self.window
        raw = striped_cache_to_host(state.saved_kv, self.mesh, SP_AXIS).reshape(32, state.layout.saved_rows, -1)
        slices = []
        for slot in range(NUM_SLOTS):
            for layer in range(len(LOOP_LAYERS)):
                owner, base = state.layout.entry(slot, layer)
                slices.append(raw[owner, base : base + 128])
        return torch.stack(slices).view(NUM_SLOTS, len(LOOP_LAYERS), 128, -1)

    def persistent_cache(self):
        return torch.cat([self.cache_natural(), self.saved_rows()], dim=2)

    def active_kv_chunk(self, start, end):
        flat = striped_cache_to_host(self.window.active_kv, self.mesh, SP_AXIS)
        natural = torch.empty_like(flat)
        natural[:, blockcyclic_positions(32, CHUNK, 2 * CHUNK)] = flat
        return self.logical(natural[0, start % CHUNK : start % CHUNK + end - start])

    def poison_window(self, byte: int) -> None:
        """Fill both sliding window cache buffers with the sentinel, leaving bank A untouched."""
        for storage in (self.window.saved_kv, self.window.active_kv):
            row_bytes = storage.shape[-1] * (1 if storage.dtype == ttnn.fp8_e4m3 else 2)
            data = torch.full((self.mesh.get_num_devices(), storage.shape[2], row_bytes), byte, dtype=torch.uint8)
            rows = upload_rows(storage, data)
            reset_rows(storage, rows)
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

    def pass2_forward(self, layer, slot, start, end, sets, hidden=None, metadata=None, *, consecutive=False):
        mla = self.pass2[layer]
        index_set = pass1_index_set(self.config, layer)
        return mla.forward(
            hidden if hidden is not None else self.to_device(_chunk_rows(slot, layer, 2, start, end), start),
            self.rope,
            self.cache,
            cache_layer_idx=LOOP_LAYERS.index(layer),
            cache_user_id=slot or 0,
            actual_start=None if metadata is not None else start,
            actual_end=None if metadata is not None else end,
            indexer_indices=sets[index_set],
            metadata=metadata,
            attention=functools.partial(
                mla.pass2_attention,
                index_set=index_set,
                window_prepared=consecutive and layer == LOOP_LAYERS[1],
                prepare_next=consecutive and layer == LOOP_LAYERS[0],
            ),
        )


def _byte_rows(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("schedule", list(SCHEDULES))
@pytest.mark.parametrize("window_format", FORMATS)
@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(0)
def test_two_bank_device(mesh_device, window_format, schedule):
    """Run the interleaved schedule; per chunk: pass 2 leaves every slot's pass-1 rows and the other slot's saved KV
    byte-identical; at the last chunk: pass 2 is deterministic (check_determinism); per slot at the end: chunked device
    output and active KV rows vs the single-shot reference on the device's bank A and top-k."""
    stage = _Stage(mesh_device, window_format)
    outputs = {(slot, L): [] for slot in range(NUM_SLOTS) for L in LOOP_LAYERS}
    # Read each layer’s active KV before the next layer overwrites it.
    active_kv_rows = {(slot, L): [] for slot in range(NUM_SLOTS) for L in LOOP_LAYERS}
    set_rows = {(slot, k): [] for slot in range(NUM_SLOTS) for k in range(len(LOOP_LAYERS))}
    tables = None
    if schedule == "media":
        tables = ChunkRotaryTables(stage.rope_setup, CHUNK, stage.rope)
    for slot, start, end in SCHEDULES[schedule]:
        if tables is not None:
            tables.stage(start, MediaPositions(grids=(MEDIA,)) if slot == 0 else MediaPositions())
        sets = stage.pass1_chunk(slot, start, end)
        for k, s in enumerate(sets):
            set_rows[(slot, k)].append(stage.indices(s, start)[: end - start])
        before = stage.persistent_cache()
        # Replaying the final chunk requires its original prefix, since a
        # slot retains only the latest saved KV.
        if (slot, start, end) == SCHEDULES[schedule][-1]:
            saved = stage.window.saved_kv
            prefix = upload_rows(saved, cache_bytes(saved))
        for L in LOOP_LAYERS:
            out = stage.output_to_torch(stage.pass2_forward(L, slot, start, end, sets, consecutive=True), start)
            outputs[(slot, L)].append(out[:, : end - start])
            active_kv_rows[(slot, L)].append(stage.active_kv_chunk(start, end))
        ttnn.synchronize_device(mesh_device)
        after = stage.persistent_cache()
        changed = (_byte_rows(after) != _byte_rows(before)).any(-1)  # [slots, layers, MAX_POSITIONS]
        assert not changed[:, :, :MAX_POSITIONS].any(), (
            f"slot {slot} chunk {start}: pass 2 changed pass-1 rows (bank A): "
            f"{changed[:, :, :MAX_POSITIONS].nonzero()[:4].tolist()}"
        )
        assert not changed[1 - slot].any(), f"slot {slot} chunk {start}: pass 2 changed the other slot's saved KV"
        for L in LOOP_LAYERS:
            cache = after[slot, LOOP_LAYERS.index(L)]
            q = torch.arange(max(0, end - 128), end)
            saved = stage.logical(cache[MAX_POSITIONS + q % 128])
            assert_equal(
                torch.cat(active_kv_rows[(slot, L)])[-len(q) :], saved, name=f"saved KV slot {slot} layer {L} end {end}"
            )
        for t in sets:
            ttnn.deallocate(t)
    _check_last_chunk_determinism(stage, SCHEDULES[schedule][-1], prefix)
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
                    window_kv=torch.cat(active_kv_rows[(slot, L)], dim=0),
                    bank_a=stage.logical(cache[:total]),
                    indices=torch.cat(set_rows[(slot, pass1_index_set(stage.config, L))], dim=0).view(1, 1, total, -1),
                )
            )
    config = window_config(window_format)
    # Slot 0 uses identical synthetic hidden states for both schedules through the tested rows.
    index_keys = stage.cache_natural(stage.index_cache)[0] if window_format == "scaled_fp8" else None
    media_freqs = None
    if tables is not None:
        full = MediaSpan(MEDIA.start, MEDIA.end, MEDIA.height, MEDIA.width)
        media_freqs = frequencies(position_ids(MAX_POSITIONS, [full])[0])
    for c in cases:
        keys = None
        if index_keys is not None and c["slot"] == 0:
            keys = rotate_index_keys(config, index_keys[LOOP_LAYERS.index(c["layer"])].bfloat16())
        _check_vs_single_shot(
            config,
            stage.weights[c["layer"]],
            rotary_freqs=media_freqs if c["slot"] == 0 else None,
            index_keys=keys,
            **c,
        )


def _check_last_chunk_determinism(stage, chunk, prefix):
    """Both pass-2 layers of the schedule's last chunk, in order, on the metadata path with persistent inputs so the
    step can be traced: repeated eager runs, trace replays and replay vs eager bit-identical (check_determinism). Pass 1
    rewrites Bank A and pass 2 restores the same prefix on each repetition, so the state the single-shot
    check reads afterwards is unchanged."""
    slot, start, end = chunk
    sets = stage.pass1_chunk(slot, start, end)
    metadata = [replicated_uint32_scalar(stage.mesh, v) for v in (slot, start, end)]
    hidden = {L: stage.to_device(_chunk_rows(slot, L, 2, start, end), start) for L in LOOP_LAYERS}

    def step():
        reset_rows(stage.window.saved_kv, prefix)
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


@torch.no_grad()
def _check_pass1(mla_ref, layer, case, bank_a, index_keys, indices):
    """Check positional keys and competitive queries independently of pass 2's device-fed inputs."""
    mla = mla_ref._mla
    idx = mla.indexer
    starts = (MEDIA.start, CHUNK, MEDIA.end)
    n = starts[-1] + 32
    x = _prompt(0, layer, 1, n)
    freq = mla_ref._freqs[:n]
    # Project the full key prefix but score only the query tiles at the three boundaries.
    keys = idx.k_norm(idx.wk(x))
    dim = idx.rope_head_dim
    pe = apply_rotary_emb(keys[..., :dim].unsqueeze(2), freq).squeeze(2)
    keys = torch.cat((pe, keys[..., dim:]), dim=-1)
    # Single BH Galaxy, synthetic seed 1, f8098386, scaled_fp8 two_slots / media.
    # Worst of 2 layers × 3 tiles of 32 queries per schedule, text then media:
    # MLA PCC/NRMSE 0.999958/0.009216 and 0.999957/0.009319.
    # Index (worse half) 0.999917/0.013060 and 0.999919/0.012928.
    # Minimum tile mean recall 0.985275 and 0.985855. The L1 CPU no-grid control reached only 0.829.
    recall_floor = 0.980
    failures = []
    for start in starts:
        rows = slice(start, start + 32)
        label = f"{case} L{layer} pass 1 at {start}"
        h = x[:, rows]
        k_pe = apply_rotary_emb(mla.wkv_a(h)[..., -dim:].unsqueeze(2), freq[rows])[0, :, 0]
        kv = measure_accuracy(
            k_pe.float(), bank_a[rows, -dim:].float(), name=label + " MLA", pcc_threshold=0.9999, nrmse_threshold=0.015
        )
        ik = measure_index_keys(
            keys[0, rows], index_keys[rows], name=label + " index", pcc_threshold=0.9998, nrmse_threshold=0.020
        )
        failures.extend(kv.failures)
        failures.extend(ik.failures)
        q = idx.wq_b(mla.q_norm(mla.wq_a(h))).view(1, 32, idx.n_heads, idx.head_dim)
        q = torch.cat((apply_rotary_emb(q[..., :dim], freq[rows]), q[..., dim:]), dim=-1)
        scales = idx.weights_proj(h.float()) * idx.n_heads**-0.5 * idx.softmax_scale
        scores = fp8_index_cpu(q, scales, keys, torch.ones(1, n))[0]
        scores.masked_fill_(torch.arange(n) > torch.arange(start, start + 32)[:, None], -torch.inf)
        want = scores.topk(idx.index_topk, dim=-1).indices
        got = indices[0, 0, rows]
        assert (got <= torch.arange(start, start + 32)[:, None]).all(), label
        assert (got.sort(dim=1).values.diff(dim=1) > 0).all(), label
        recall = topk_recall(topk_hits(got, want), want).mean().item()
        logger.info(f"{label}: MLA {kv.pcc:.6f}/{kv.nrmse:.6f}, index {ik.pcc:.6f}/{ik.nrmse:.6f}, recall {recall:.6f}")
        if recall < recall_floor:
            failures.append(f"{label} recall {recall:.6f} < {recall_floor}")
    assert not failures, failures


def _check_vs_single_shot(
    config, weights, case, layer, slot, chunks, *, out, window_kv, bank_a, indices, rotary_freqs=None, index_keys=None
):
    """LoopPass2MLAReference single-shot over the slot's prompt (positions 0 .. end of its last chunk) on the device's
    bank A and top-k vs the chunked device output, per chunk (two_bank.output, which gates the fitted gain) and over the
    first W rows from each SP shard start (``_windows``: the carry readers and the halo readers), and vs the active buffer's
    rows of every position, each read right after its chunk. Control: the device output scaled by each of
    SCALE_FAULTS must fail the output bar."""
    window, total = config.loop_window_size, chunks[-1][1]
    mla_ref = SparseMLAReference(config, weights, seq_len=MAX_POSITIONS, rotary_freqs=rotary_freqs)
    if index_keys is not None:
        _check_pass1(mla_ref, layer, case, bank_a, index_keys, indices)
    ref = LoopPass2MLAReference(mla_ref, window=window, latent_dim=config.kv_lora_rank).forward(
        _prompt(slot, layer, 2, total), kvpe_a=bank_a, indices_a=indices, actual_start=0
    )
    window_metrics, kv_failures = check(f"L{layer} active KV rows", ref.kvpe, window_kv, BARS["two_bank.ring"])
    logger.info(f"[{case}] L{layer}: active KV rows {window_metrics} over {total} positions")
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
    assert not kv_failures, kv_failures


def test_window_check_catches_a_wrong_carry():
    """Control (CPU only): the chunk-start window check that certifies the carry fails when the carry is wrong.
    The reference runs chunk 2 of a prompt with a zeroed carry, and with the carry of the wrong positions (0..W-2, as a
    misplaced saved KV row read would give), against the same reference run single-shot; the correct carry passes."""
    config = window_config("scaled_fp8")
    W, n = config.loop_window_size, CHUNK + 1024
    mla_ref = SparseMLAReference(config, glm_random_mla_weights(config, 1, GLM54_SYNTHETIC_SEED), seq_len=MAX_POSITIONS)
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
@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(0)
def test_two_bank_traced(mesh_device, window_format):
    """Replay both layers on an interleaved schedule. Poison both cache buffers before
    each run so missing writes fail the exact cache and output comparisons against eager."""
    stage = _Stage(mesh_device, window_format)
    # Capture the paired sliding window cache transfer together with its consumer.
    layers = LOOP_LAYERS
    schedule = SCHEDULES["two_slots"]

    def inputs(slot, start, end):
        return [stage.to_device(_chunk_rows(slot, layer, 2, start, end), start) for layer in layers]

    def forward(sets, hidden, metadata):
        return [
            stage.pass2_forward(layer, None, None, None, sets, x, metadata, consecutive=True)
            for layer, x in zip(layers, hidden, strict=True)
        ]

    def attach(controller):
        for mla in stage.pass2.values():
            mla.set_trace_controller(controller)

    stage.poison_window(SAVED_KV_SENTINEL_BYTE)
    eager = []
    for slot, start, end in schedule:
        sets = stage.pass1_chunk(slot, start, end)
        metadata = [replicated_uint32_scalar(mesh_device, v) for v in (slot, start, end)]
        outputs = forward(sets, inputs(slot, start, end), metadata)
        eager.append([stage.output_to_torch(t, start) for t in outputs])
    ttnn.synchronize_device(mesh_device)
    eager_cache = _byte_rows(stage.persistent_cache())
    assert (eager_cache[:, :, MAX_POSITIONS:] != SAVED_KV_SENTINEL_BYTE).any(), "the eager schedule saved no KV"
    # Persistent inputs the capture reads; their contents change between replays.
    slot0, start0, end0 = schedule[0]
    p_meta = [replicated_uint32_scalar(mesh_device, v) for v in (slot0, start0, end0)]
    p_hidden = inputs(slot0, start0, end0)
    p_sets = [ttnn.clone(s) for s in stage.pass1_chunk(slot0, start0, end0)]
    with TracedStep(
        mesh_device, lambda: forward(p_sets, p_hidden, p_meta), attach=attach, detach=lambda: attach(None)
    ) as trace:
        trace.capture()
        stage.poison_window(SAVED_KV_SENTINEL_BYTE)
        filled = _byte_rows(stage.persistent_cache())
        assert (
            filled[:, :, MAX_POSITIONS:] == SAVED_KV_SENTINEL_BYTE
        ).all(), "the saved KV was not reset to the sentinel"
        assert torch.equal(
            filled[:, :, :MAX_POSITIONS], eager_cache[:, :, :MAX_POSITIONS]
        ), "resetting saved KV changed bank A"
        for k, (slot, start, end) in enumerate(schedule):
            for src, dst in zip(stage.pass1_chunk(slot, start, end), p_sets, strict=True):
                ttnn.copy(src, dst)
            for dst, v in zip(p_meta, (slot, start, end), strict=True):
                ttnn.copy(replicated_uint32_scalar(mesh_device, v), dst)
            for src, dst in zip(inputs(slot, start, end), p_hidden, strict=True):
                ttnn.copy(src, dst)
            trace.replay()
            for layer, out, expected in zip(layers, trace.output, eager[k], strict=True):
                got = stage.output_to_torch(out, start)
                assert torch.equal(got, expected), f"L{layer} traced slot {slot} chunk {start} differs from eager"
            logger.info(f"[{window_format}] traced replay slot {slot} chunk {start}-{end}: bit-identical to eager")
        traced_cache = _byte_rows(stage.persistent_cache())
        differ = (traced_cache != eager_cache).any(-1)  # [slots, layers, MAX_POSITIONS]
        assert (
            not differ.any()
        ), f"cache rows after the traced schedule differ from eager: {differ.nonzero()[:4].tolist()}"


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (sparse SDPA, KV dispatch) are Blackhole-only")
@pytest.mark.timeout(0)
def test_two_bank_presend_matches_inline_dispatch(mesh_device):
    """Pass-2 pre-send: a layer whose successor reuses its top-k set sends the successor's bank-A rows beside its own
    attention into the compact buffer it does not read, and the successor receives only its active KV rows. The successor's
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
                        prepare_next=bool(next_step),
                        window_prepared=not next_step,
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

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for GLM-5.4 two-bank attention, decoder, index and dispatch benchmarks."""

import functools
import gc
import time
from unittest.mock import patch

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import stage_config
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import (
    replicated_uint32_scalar,
    reset_rows,
)
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_mla_weights
from models.demos.deepseek_v3_d_p.tests.measure.timing import free
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import (
    GLM_1M_START,
    glm_1m_topk,
    seeded_kvpe_cache,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import (
    BOX,
    CHUNK_TOKENS,
    CI_RUN,
    SCENARIO_CACHE_TOKENS,
    RealData,
    chunk_topk,
    fill_prefix,
    prefix_chunk_input,
)
from models.demos.deepseek_v3_d_p.tt.glm54.mla import Pass2Attention, TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep, SparseKvDispatchPart
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

SENTINEL = 0xFFFFFFFF
LOOP_LAYERS = (1, 2)  # The dispatch comparison runs a single full/shared pair.
FIRST_GROUP = (1, 2, 3)  # Full, shared sender, shared receiver.
LOOP_GROUPS = ((26, 27, 28), (30, 31))  # The first two pass-1 top-k sets at 1M.
CACHE_LAYERS = 5
KV_FORMAT = "scaled_fp8"
CAPTURE_MODEL = "glm_5_3"
FILL_VARIANTS = 4  # Cycle through seeded chunks when filling bank A.
# Only warm and long have synthetic timing targets. The 1M request ends at 1,044,480 tokens.
PRIOR_SCENARIO = dict(
    sorted(
        (
            {tokens: name for name, tokens in SCENARIO_CACHE_TOKENS.items()}
            | {p: f"prior{p}" for p in (0, 102_400, 256_000, GLM_1M_START)}
        ).items()
    )
)
PRIOR_KV = list(PRIOR_SCENARIO)
SHARED_ROLES = ("shared_presend", "boundary", "shared_last")
ROLES = ("first_full", *SHARED_ROLES)


# Calibrated on the last GLM-5.3 1M chunk (160 queries per chip, 2,048 entries each).
# L14 averaged 8.3k distinct rows per chip (47% of picks in chunk) and L62 averaged 46.5k (18%).
# After sampling the current chunk, draw a fraction ``rand`` from all earlier positions and the rest from a shared pool.
TOPK_PROFILES = {
    "median": dict(chunk=0.5, rand=0.0, hot=5500),
    "max": dict(chunk=0.18, rand=0.02, hot=38000),
}


def synthetic_topk(start: int, sp: int, tp: int, rows: int, topk: int, profile: str, seed: int) -> np.ndarray:
    """Generate causal top-k indices in rotated chip order, uint32 [sp, tp, rows, topk].

    Each query at p gets min(topk, p + 1) distinct sorted positions through p, then sentinels.
    """
    prof = TOPK_PROFILES[profile]
    positions = np.array(rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp))
    hot = (
        np.random.default_rng(seed).choice(start, min(prof["hot"], start), replace=False)
        if start
        else np.zeros(0, dtype=np.int64)
    )
    out = np.full((sp, tp, rows, topk), SENTINEL, dtype=np.uint32)
    for s in range(sp):
        for t in range(tp):
            for r in range(rows):
                p = int(positions[s][t * rows + r])
                rng = np.random.default_rng((seed, p))
                n = min(topk, p + 1)
                in_chunk = p - start + 1
                k_chunk = max(0, min(in_chunk, max(round(prof["chunk"] * n), n - start)))
                parts = [start + rng.choice(in_chunk, k_chunk, replace=False)] if k_chunk else []
                rest = n - k_chunk
                k_rand = min(rest, round(prof["rand"] * n)) if start else 0
                k_hot = rest - k_rand
                if k_hot > len(hot):
                    k_rand, k_hot = k_rand + k_hot - len(hot), len(hot)
                if k_hot:
                    parts.append(hot[rng.choice(len(hot), k_hot, replace=False)])
                if k_rand:
                    taken, got = set(np.concatenate(parts).tolist()) if parts else set(), []
                    while len(got) < k_rand:
                        for v in rng.integers(0, start, size=2 * (k_rand - len(got)) + 8).tolist():
                            if v not in taken and len(got) < k_rand:
                                taken.add(v)
                                got.append(v)
                    parts.append(np.array(got))
                if n:
                    out[s, t, r, :n] = np.sort(np.concatenate(parts))
    return out


def _device_tensors(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ttnn.from_device(t))]


def two_bank_config(capacity: int, groups):
    """Keep production IDs at 1M. Give each borrowed group one pass-1 indexer."""
    if groups == (LOOP_LAYERS,):
        return glm54_reduced_config(capacity)
    config = glm_5_4_hf_config(capacity)
    if groups == LOOP_GROUPS:
        return config
    for group in groups:
        for i, layer in enumerate(group):
            config.indexer_types[layer] = "full" if i == 0 else "shared"
    config.loop_first_layer, config.loop_last_layer = groups[0][0], groups[-1][-1]
    return config


def _flat_chip_order(sp: int, start: int) -> torch.Tensor:
    """Map chip-major rows to their original positions in the chunk."""
    return torch.tensor(rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp)).flatten() - start


def natural_from_chips(per_chip: np.ndarray, start: int, sp: int) -> np.ndarray:
    """Restore natural row order from rotated chip shards, preserving the index bits as int32."""
    _, tp, rows, topk = per_chip.shape
    positions = np.array(rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp)) - start
    natural = np.empty((CHUNK_TOKENS, topk), dtype=np.int32)
    seen = np.zeros(CHUNK_TOKENS, dtype=bool)
    for s in range(sp):
        for t in range(tp):
            idx = positions[s][t * rows : (t + 1) * rows]
            natural[idx] = per_chip[s, t].view(np.int32)
            seen[idx] = True
    assert seen.all(), "the chips do not cover every row of the chunk"
    return natural


def chips_from_natural(natural: np.ndarray, start: int, sp: int, tp: int) -> np.ndarray:
    """Split natural-order top-k into rotated uint32 shards [sp, tp, rows, topk]."""
    rows = CHUNK_TOKENS // (sp * tp)
    positions = np.array(rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp)) - start
    return np.stack(
        [np.stack([natural[positions[s][t * rows : (t + 1) * rows]] for t in range(tp)]) for s in range(sp)]
    ).view(np.uint32)


def topk_to_device(mesh_device, natural: np.ndarray, start: int) -> ttnn.Tensor:
    """Upload natural-order int32 indices as rotated uint32 shards."""
    sp, tp = mesh_device.shape[SP_AXIS], mesh_device.shape[TP_AXIS]
    host = chips_from_natural(natural, start, sp, tp)
    return ttnn.from_torch(
        torch.from_numpy(host.view(np.int32)),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, 1)),
    )


def topk_from_device(mesh_device, topk: ttnn.Tensor, start: int) -> np.ndarray:
    """Read the per-chip top-k back as natural-order int32 indices."""
    host = ttnn.to_torch(
        topk, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=tuple(mesh_device.shape))
    )
    per_chip = host.to(torch.int64).numpy().astype(np.uint32).view(np.int32)
    return natural_from_chips(per_chip, start, mesh_device.shape[SP_AXIS])


class TwoBankSparseSdpaPerfCase:
    """Set up one or two top-k groups over a single user's KV cache.

    Each group shares a pass-1 top-k set. Both 1M groups use the same top-k profile.
    For GLM-5.3 captures, the full MLA Block uses pretrained weights. Its captured input
    stands in for the pass-2 inputs. Shared MLA Blocks use random weights.

    Synthetic cases use seeded inputs and weights with generated top-k or recorded
    1M top-k. The saved KV is synthetic. TransformerBlocks take the raw input
    before normalization.
    """

    def __init__(
        self,
        mesh_device,
        prior: int,
        topk_profile: str = "median",
        real_data: RealData | None = None,
        staged_topk_layer: int | None = None,
        *,
        groups=(FIRST_GROUP,),
        second_real_data: RealData | None = None,
        module_factory=None,
        raw_input: bool = False,
        distinct_bank_a: bool = False,
    ):
        self.mesh, self.prior, self.profile = mesh_device, prior, topk_profile
        self.real, self.second_real = real_data, second_real_data
        self.staged_layer = staged_topk_layer
        self.groups = groups
        self.ids = tuple(layer for group in groups for layer in group)
        assert len(groups) in (1, 2) and len(self.ids) <= CACHE_LAYERS, groups
        for group in groups:
            assert len(group) >= 2 and group == tuple(range(group[0], group[0] + len(group))), group
        self.group_of = {layer: g for g, group in enumerate(self.groups) for layer in group}
        self.timed_group = len(self.groups) - 1
        if staged_topk_layer is not None:
            assert real_data is None and prior == GLM_1M_START, "the staged 1M top-k is the last chunk of the request"
            self.profile = f"GLM-5.3 1M L{staged_topk_layer}"
        if real_data is not None:
            self.profile = f"real {real_data.layer}" + (f", {second_real_data.layer}" if second_real_data else "")
        assert (second_real_data is None) or len(self.groups) == 2
        self.sp, self.tp = mesh_device.shape[SP_AXIS], mesh_device.shape[TP_AXIS]
        self.capacity = prior + CHUNK_TOKENS  # Bank A includes the timed chunk.
        self.config = two_bank_config(self.capacity, self.groups)
        self.kv_format = WINDOW_FORMATS[KV_FORMAT]
        self.config.loop_window_format = KV_FORMAT
        self.cache_layers = CACHE_LAYERS
        topology = per_axis_topology(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
        self.window = None
        self.common = dict(
            seq_len=self.capacity,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            topology=topology,
            is_chunked=True,
            active_seq_len=CHUNK_TOKENS,
            slot_num=1,
            layer_num=CACHE_LAYERS,
            first_layer_idx=self.ids[0],
            sparse_kv_cache_format=self.kv_format,
        )
        self.p2 = stage_config(self.config, (2,))  # Pass 2 reuses pass-1 indices.
        self.group_data = [real_data, second_real_data][: len(self.groups)]
        weights = {L: glm_random_mla_weights(self.config, L, GLM54_SYNTHETIC_SEED) for L in self.ids}
        for group, data in zip(self.groups, self.group_data):
            if data is not None:
                weights[group[0]] = data.weights(self.config)
        factory = module_factory or (
            lambda layer, w, case: (
                TtGlm54LoopMLA(
                    case.p2,
                    w,
                    mesh_device,
                    layer_idx=layer,
                    get_sliding_window_cache=case.get_sliding_window_cache,
                    **case.common,
                ),
                None,
            )
        )
        self.mla_by_layer, self.transformer_blocks = {}, {}
        for layer in self.ids:
            self.mla_by_layer[layer], transformer_block = factory(layer, weights[layer], self)
            if transformer_block is not None:
                self.transformer_blocks[layer] = transformer_block
        self.cache = init_mla_kv_cache(
            cache_format=self.kv_format,
            hf_config=self.config,
            mesh_device=mesh_device,
            seq_len=self.capacity,
            mesh_shape=list(mesh_device.shape),
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=CACHE_LAYERS,
            num_users=1,
            tp_axis=TP_AXIS,
        )
        self.rope = RotarySetup(self.config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
            self.capacity, CHUNK_TOKENS
        )
        self.shard_dims = [None, None]
        self.shard_dims[TP_AXIS], self.shard_dims[SP_AXIS] = -1, -2
        self.metadata = [replicated_uint32_scalar(mesh_device, v) for v in (0, prior, prior + CHUNK_TOKENS)]
        self.index_sets = {
            g: g for g in range(len(self.groups))
        }  # a group's top-k set number, its key in the held list
        self.topk_rows = tuple(self.mla_by_layer[self.ids[0]].indexer_indices_shape()[2:])
        self.topks = {g: self._make_topk(g) for g, data in enumerate(self.group_data) if data is None}
        self.pass1_natural = {}  # Natural order, int32 [CHUNK_TOKENS, topk].
        self._pass1_weights = {group[0]: weights[group[0]] for group, data in zip(self.groups, self.group_data) if data}
        timed_data = self.group_data[self.timed_group]
        if timed_data is None:
            g = torch.Generator().manual_seed(4242)
            self.hidden = self._to_device(torch.randn(1, 1, CHUNK_TOKENS, self.config.hidden_size, generator=g))
        else:
            self.hidden = self._chunk_input(timed_data, prior)
        self.hidden_raw = self._raw_chunk_input(timed_data, prior) if raw_input else None
        t0 = time.perf_counter()
        # Accuracy-only mirror for an independent dense gather. Preserve the
        # exact bank-A bytes as they are seeded, then append each layer's
        # active KV before the next layer reuses it.
        self.dense = None
        if distinct_bank_a:
            self.dense = init_mla_kv_cache(
                cache_format=self.kv_format,
                hf_config=self.config,
                mesh_device=self.mesh,
                seq_len=self.capacity + 2 * CHUNK_TOKENS,
                mesh_shape=list(self.mesh.shape),
                sp_axis=SP_AXIS,
                num_kvpe_cache_layers=self.cache_layers,
                tp_axis=TP_AXIS,
            )
        self._fill_bank_a(distinct_bank_a)
        self.prefix = None
        if self.prior:
            h = self.window.saved_kv
            self.prefix = seeded_kvpe_cache(
                self.mesh,
                1,
                h.shape[2] * self.mesh.get_num_devices(),
                "fp8",
                ttnn.ShardTensorToMesh(self.mesh, dim=2),
                2000,
            )
            self.prefix.update_tensor_topology(h.tensor_topology())
        self.reset_saved_kv()
        ttnn.synchronize_device(mesh_device)
        self._pass1_weights = None
        print(f"two-bank case bank A fill: {time.perf_counter() - t0:.1f} s ({self.profile})")

    @property
    def topk(self) -> ttnn.Tensor:
        """The timed group's top-k set."""
        return self.topks[self.timed_group]

    def _make_topk(self, group: int) -> ttnn.Tensor:
        """Use recorded 1M indices or generate a seeded top-k set."""
        rows, topk = self.topk_rows
        if self.staged_layer is not None:
            indices = glm_1m_topk(self.staged_layer, required=CI_RUN)
            return topk_to_device(self.mesh, indices.reshape(CHUNK_TOKENS, topk).astype(np.int32), self.prior)
        host = synthetic_topk(self.prior, self.sp, self.tp, rows, topk, self.profile, seed=17 + 100 * group)
        return ttnn.from_torch(
            torch.from_numpy(host.view(np.int32)),  # uint32 bits through int32
            device=self.mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.sp, self.tp), dims=(0, 1)),
        )

    def _to_device(self, hidden: torch.Tensor) -> ttnn.Tensor:
        return ttnn.from_torch(
            hidden.to(torch.bfloat16),
            device=self.mesh,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=self.shard_dims),
        )

    def _chunk_input(self, data: RealData, start: int) -> ttnn.Tensor:
        """Load normalized MLA input. At whole-chunk boundaries, SP shards are already in device order."""
        assert start % CHUNK_TOKENS == 0, start
        return prefix_chunk_input(
            self.mesh, self.config, start, chunk=CHUNK_TOKENS, shard_dims=self.shard_dims, real_data=data
        )

    def _raw_chunk_input(self, data: RealData | None, start: int) -> ttnn.Tensor:
        """Load the decoder input before normalization and rotate it into chip order."""
        assert data is not None, "a TransformerBlock's input is the real prompt's captured layer input"
        h = read_sharded_rows(data.captured, data.captured.name, start, start + CHUNK_TOKENS)
        return self._to_device(h.reshape(1, 1, CHUNK_TOKENS, -1)[:, :, _flat_chip_order(self.sp, start)])

    def distinct_rows_chip0(self, group: int | None = None) -> int:
        """Count distinct historical bank-A rows requested by chip 0."""
        topk = self.topks[self.timed_group if group is None else group]
        host = ttnn.to_torch(ttnn.get_device_tensors(topk)[0]).to(torch.int64) & 0xFFFFFFFF
        return int(host[(host < self.prior)].unique().numel())

    def _packed_rows(self, seed: int, *, shard=False) -> ttnn.Tensor:
        """Shard a full chunk for accuracy checks, or replicate a chip's rows for timing setup."""
        storage = self.cache.storage
        rows = seeded_kvpe_cache(
            self.mesh,
            1,
            CHUNK_TOKENS if shard else CHUNK_TOKENS // (self.sp * self.tp),
            "fp8",
            ttnn.ShardTensorToMesh(self.mesh, dim=2) if shard else ttnn.ReplicateTensorToMesh(self.mesh),
            seed,
        )
        rows.update_tensor_topology(storage.tensor_topology())  # each chip writes its own rows of the chunk
        return rows

    def _write_chunk(self, rows: ttnn.Tensor, start: int, layers=None) -> None:
        for cache in (self.cache, self.dense):
            if cache is not None:
                self._write_rows(cache, rows, start, layers)

    def snapshot_active_kv(self, layer):
        zero = replicated_uint32_scalar(self.mesh, 0)
        for offset in (0, CHUNK_TOKENS):
            rows = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
                self.window.active_kv,
                zero,
                replicated_uint32_scalar(self.mesh, offset),
                first_layer=0,
                num_read_layers=1,
                num_layers=1,
                chunk_size_global=CHUNK_TOKENS,
                cluster_axis=SP_AXIS,
                tp_axis=TP_AXIS,
            )
            rows.update_tensor_topology(self.dense.storage.tensor_topology())
            self._write_rows(self.dense, rows, self.capacity + offset, [self.ids.index(layer)])
            free(rows)

    def _write_rows(self, cache, rows, start, layers):
        for layer in range(self.cache_layers) if layers is None else layers:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache.storage,
                rows,
                slot_idx=0,
                layer_idx=layer,
                num_layers=self.cache_layers,
                kv_actual_global=start,
                cluster_axis=None,
            )

    def _fill_bank_a(self, distinct: bool) -> None:
        """Fill bank A through the timed chunk. For captured groups, pass 1 fills the full MLA
        Block's slot and the shared slots stay zero. Seed all other slots.
        """
        real_groups = [g for g in range(len(self.groups)) if self.group_data[g] is not None]
        real_slots = {self.ids.index(layer) for g in real_groups for layer in self.groups[g]}
        synthetic = [slot for slot in range(self.cache_layers) if slot not in real_slots]
        if distinct:
            for slot in synthetic:
                self._fill_bank_a_synthetic([slot], seed=1000 + slot * FILL_VARIANTS, shard=True)
        else:
            self._fill_bank_a_synthetic(synthetic)
        for g in real_groups:
            self.pass1_natural[g] = self._fill_bank_a_real(self.groups[g][0], self.group_data[g])
            self.topks[g] = topk_to_device(self.mesh, self.pass1_natural[g], self.prior)

    def _fill_bank_a_synthetic(self, slots, *, seed=1000, shard=False) -> None:
        """Fill the selected slots through the normal cache write path."""
        if not slots:
            return
        variants = [self._packed_rows(seed + v, shard=shard) for v in range(FILL_VARIANTS)]
        for c in range(self.capacity // CHUNK_TOKENS):
            self._write_chunk(variants[c % FILL_VARIANTS], c * CHUNK_TOKENS, slots)
        free(variants)

    def _fill_bank_a_real(self, layer: int, data: RealData) -> np.ndarray:
        """Replay the captured prefix and timed chunk with the full MLA Block's pass-1 weights.

        The final forward writes the current KV rows and returns the group's top-k
        in natural row order as int32 [CHUNK_TOKENS, topk].
        """
        slot = self.ids.index(layer)
        # Align the first layer index with the cache slot so the pre-send reads the shared MLA Block's slot.
        mla = ttMLA(
            self.config,
            self._pass1_weights[layer],
            self.mesh,
            layer_idx=layer,
            **dict(self.common, first_layer_idx=layer - slot),
        )
        index_cache = init_kvpe_cache(
            kvpe_cache_head_dim=self.config.index_head_dim,
            mesh_device=self.mesh,
            seq_len=self.capacity,
            mesh_shape=list(self.mesh.shape),
            sp_axis=SP_AXIS,
            num_kvpe_cache_layers=mla._indexer.index_cache_layers,
            num_users=1,
            dtype=ttnn.bfloat8_b,
            tp_axis=TP_AXIS,
        )
        chunk_input = functools.partial(self._chunk_input, data)
        fill_prefix(
            mla,
            self.cache,
            slot,
            index_cache,
            rope=self.rope,
            cache=self.prior,
            chunk=CHUNK_TOKENS,
            chunk_input=chunk_input,
        )
        x = chunk_input(self.prior)
        idx = chunk_topk(
            mla, x, self.rope, self.cache, start=self.prior, cache_layer_idx=slot, index_kv_cache=index_cache
        )
        natural = topk_from_device(self.mesh, idx, self.prior)
        free([x, idx])
        ttnn.synchronize_device(self.mesh)
        if mla._dispatch is not None:
            mla._dispatch.invalidate()  # Keep pass-1 plans and pre-sends out of pass 2.
        free(index_cache)
        del mla
        gc.collect()
        return natural

    def reset_saved_kv(self) -> None:
        """Rewind the synthetic per-layer rings without allocating while a trace is live."""
        if self.prefix is not None:
            reset_rows(self.window.saved_kv, self.prefix)

    def _step_kwargs(self, layer: int, presend: bool, **window):
        """Only pre-send to a consecutive layer reusing this pass-1 top-k set."""
        group = self.group_of[layer]
        presend = presend and self.group_of.get(layer + 1) == group
        return dict(
            cache_layer_idx=self.ids.index(layer),
            cache_user_id=0,
            indexer_indices=self.topks[group],
            metadata=self.metadata,
            attention=Pass2Attention(self.mla_by_layer[layer], index_set=self.index_sets[group], **window),
            next_step=PresendStep(layer_offset=1) if presend else None,
        )

    def forward(self, layer: int, *, presend: bool = True, **window) -> ttnn.Tensor:
        """Run pass-2 attention with device metadata for trace replay."""
        return self.mla_by_layer[layer].forward(
            self.hidden, self.rope, self.cache, **self._step_kwargs(layer, presend, **window)
        )

    def forward_transformer_block(self, layer: int, *, presend: bool = True, **window) -> ttnn.Tensor:
        """Run the pass-2 TransformerBlock on the raw captured input."""
        out, _ = self.transformer_blocks[layer].forward(
            self.hidden_raw, self.rope, self.cache, **self._step_kwargs(layer, presend, **window)
        )
        return out

    def timing_metadata(self, device_params):
        """Metrics shared by all MLA and TransformerBlock roles in this case."""
        return {
            "mesh": "8x4",
            "sp_axis": SP_AXIS,
            "chunk_tokens": CHUNK_TOKENS,
            "cache_tokens": self.prior,
            "fabric": device_params["fabric_config"].name,
            "fabric_payload_bytes": model_fabric_payload("glm_5_4"),
            "kv_cache_format": KV_FORMAT,
            "topk_profile": self.profile,
        }

    def role_steps(self, role: str, *, transformer_block: bool = False):
        """Bind one schedule position. Only the first layer pays for the shared write extent and initial restore."""
        run = self.forward_transformer_block if transformer_block else self.forward
        first, shared = self.ids[:2]
        layer = {"first_full": first, "full": self.groups[-1][0]}.get(role, shared)
        mla = self.mla_by_layer[layer]
        index = mla._two_bank
        initial = role == "first_full"
        self.reset_saved_kv()
        if not initial:
            # The benchmark may omit layers between groups. Only a shared receiver
            # inherits the first layer's prefix and prepared window directly.
            free(self.forward(first, prepare_next=True))
        entry = mla._dispatch.prefetched[shared] if role in SHARED_ROLES else None

        def prepare():
            self.reset_saved_kv()
            if not initial:
                self.window.restore(self.metadata, layer - self.config.loop_first_layer)

        def step():
            if entry is not None:
                mla._dispatch.prefetched[shared] = entry
            elif not initial:
                # A new group builds its own list even on a repeated sample.
                index.drop_joint()
                mla._dispatch.prefetched.pop(layer, None)
            return run(
                layer,
                presend=role not in ("boundary", "shared_last"),
                prepare_next=role != "shared_last",
                window_prepared=not initial,
            )

        if role == "full":
            prepare()
        # On a shared layer compare the sequentially prepared prefix to the
        # independent sample setup used by eager timing and replay.
        sequential = self._check_production_path(role, layer, step)
        if role in SHARED_ROLES:
            prepare()
            fresh = step()
            for chip, (a, b) in enumerate(zip(_device_tensors(sequential), _device_tensors(fresh), strict=True)):
                assert torch.equal(a, b), (role, chip, "rewound vs sequential")
            free(fresh)
        free(sequential)
        if role == "shared_presend":
            # Consume the pre-send in the terminal layer.
            receiver = layer + 1
            free(
                self._check_production_path(
                    "shared_last",
                    receiver,
                    lambda: self.forward(receiver, presend=False, window_prepared=True),
                )
            )
        return prepare, step

    def _check_production_path(self, role: str, layer: int, step) -> ttnn.Tensor:
        """Check every dispatch in order, including any overlapped prefix send."""
        part = SparseKvDispatchPart
        want = {
            "first_full": ([part.ALL, part.PREFIX], [True]),
            "shared_presend": ([part.REST, part.PREFIX], [False]),
            "shared_last": ([part.REST], [False]),
            "boundary": ([part.REST], [False]),
            "full": ([part.ALL, part.PREFIX], [True]),
        }[role]
        mla = self.mla_by_layer[layer]
        index = mla._two_bank
        send, joint_for = mla._kv_send, index.joint_for
        parts, built = [], []

        def recording_send(storage, output, plan, part, slot):
            parts.append(part)
            return send(storage, output, plan, part, slot)

        def recording_joint_for(index_set, topk_indices):
            joint, was_built = joint_for(index_set, topk_indices)
            built.append(was_built)
            return joint, was_built

        with (
            # Compile the trace-only grid placement during this existing untimed call.
            patch.object(mla, "_trace_controller", SubDeviceTraceController(self.mesh)),
            patch.object(self.window, "write", wraps=self.window.write) as write,
            patch.object(mla, "_kv_send", recording_send),
            patch.object(index, "joint_for", recording_joint_for),
            patch.object(index, "start_chunk", wraps=index.start_chunk) as start_chunk,
            patch.object(
                ttnn.experimental,
                "transfer_sliding_window_kv_cache",
                wraps=ttnn.experimental.transfer_sliding_window_kv_cache,
            ) as transfer,
        ):
            result = step()
        ttnn.synchronize_device(self.mesh)
        write.assert_called_once()
        expected_cores = mla._dispatch_cores if part.PREFIX in want[0] else None
        assert write.call_args.kwargs["sub_core_grids"] == expected_cores, role
        mode = ttnn.experimental.WindowTransfer
        local = layer - self.config.loop_first_layer
        expected = [(local, mode.RESTORE)] if role == "first_full" else []
        expected.append((local, mode.SAVE if role == "shared_last" else mode.SAVE_RESTORE))
        assert [(call.kwargs["layer"], call.kwargs["mode"]) for call in transfer.call_args_list] == expected, role
        assert start_chunk.call_count == int(role == "first_full"), f"{role}: {start_chunk.call_count} chunk starts"
        print(f"production path {role} (layer {layer}): sends {parts}, joint list built {built}")
        assert (parts, built) == want, f"{role}: got {(parts, built)}, expected {want}"

        return result

    def get_sliding_window_cache(self, mla: TtGlm54LoopMLA) -> SlidingWindowCache:
        if self.window is None:
            self.window = SlidingWindowCache(mla)
        return self.window

    def attach(self, controller) -> None:
        """Register MLA Blocks that switch sub-device managers during a pre-send."""
        for mla in self.mla_by_layer.values():
            mla.set_trace_controller(controller)

    def detach(self) -> None:
        self.attach(None)

    def free(self) -> None:
        free([self.prefix, *self.topks.values(), self.hidden, self.hidden_raw, *self.metadata, self.cache.storage])
        self.mla_by_layer.clear()
        self.transformer_blocks.clear()
        gc.collect()


def two_bank_mesh_params():
    return [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"),
                l1_small_size=GLM54Adapter.l1_small_size,
                trace_region_size=64 * 1024 * 1024,
            ),
            id="8x4-torus-xy",
            marks=[
                pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
                pytest.mark.skipif(BOX is None or BOX.name != "Galaxy", reason="the GLM-5.4 loop stage is Galaxy 8x4"),
            ],
        )
    ]

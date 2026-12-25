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
    real_data_for,
)
from models.demos.deepseek_v3_d_p.tt.glm54.mla import BankA, Pass2Attention, TtGlm54LoopMLA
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
FIRST_GROUP = (1, 2, 3)  # Leader, timed follower, pre-send destination.
LOOP_GROUPS = ((26, 27, 28, 29), (30, 31))  # Adjacent pass-1 groups for synthetic and 1M cases.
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
SHARED_ROLES = ("shared_presend", "shared_last")
FIRST_ROLES = ("first_full", *SHARED_ROLES)
BOUNDARY_ROLES = ("boundary", "full")
ROLES = (*FIRST_ROLES, *BOUNDARY_ROLES)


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


def boundary_groups(target: RealData):
    """Place the other capture immediately before the measured leader so the pre-send changes routes."""
    previous = real_data_for(CAPTURE_MODEL, "L58-median" if target.layer == 42 else "L42-max")
    if reason := previous.missing():
        pytest.fail(reason) if CI_RUN else pytest.skip(reason)
    layer = target.layer
    return dict(real_data=previous, second_real_data=target, groups=((layer - 2, layer - 1), (layer, layer + 1)))


def two_bank_config(capacity: int, groups):
    """Keep production IDs for synthetic and 1M cases. Give each borrowed group one pass-1 indexer."""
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


class TwoBankSparseSdpaPerfCase:
    """Set up one or two top-k groups over a single user's KV cache.

    Each group shares a pass-1 top-k set. Boundaries switch to the next group's recorded routes.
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
        self.staged_layer = staged_topk_layer
        self.groups = groups
        self.ids = tuple(layer for group in groups for layer in group)
        assert len(groups) in (1, 2) and self.ids == tuple(range(self.ids[0], self.ids[-1] + 1)), groups
        assert all(len(group) >= 2 for group in groups), groups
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
        self.cache_layers = len(self.ids)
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
            layer_num=self.cache_layers,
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
            num_kvpe_cache_layers=self.cache_layers,
            num_users=1,
            tp_axis=TP_AXIS,
        )
        self.rope = RotarySetup(self.config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
            self.capacity, CHUNK_TOKENS
        )
        self.shard_dims = [None, None]
        self.shard_dims[TP_AXIS], self.shard_dims[SP_AXIS] = -1, -2
        self.metadata = [replicated_uint32_scalar(mesh_device, v) for v in (0, prior, prior + CHUNK_TOKENS)]
        self.plans = {}
        self.topk_rows = tuple(self.mla_by_layer[self.ids[0]].indexer_indices_shape()[2:])
        self.topks = {g: self._make_topk(g) for g, data in enumerate(self.group_data) if data is None}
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

    def _make_topk(self, group: int) -> ttnn.Tensor:
        """Use recorded 1M indices or generate a seeded top-k set."""
        rows, topk = self.topk_rows
        if self.staged_layer is not None:
            # Keep the reported 1M profile fixed. Each group records a separate physical plan.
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

    def distinct_rows_chip0(self, roles) -> dict[str, dict[str, int]]:
        """Count distinct bank A rows requested by chip 0, including the current chunk."""
        counts = {}
        for group, topk in self.topks.items():
            host = ttnn.to_torch(ttnn.get_device_tensors(topk)[0]).to(torch.int64) & 0xFFFFFFFF
            rows = host[host < self.capacity].unique()
            counts[group] = (int((rows < self.prior).sum()), rows.numel())

        metrics = {}
        for role in roles:
            historical, consumed = counts[self.timed_group if role == "full" else 0]
            sent = counts[self.timed_group][1] if role == "boundary" else consumed
            metrics[role] = {
                "distinct_historical_rows_chip0": historical,
                "consumed_rows_chip0": consumed,
                "presend_rows_chip0": 0 if role == "shared_last" else sent,
            }
        return metrics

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
        """Pass 1 writes captured leaders. Seed the remaining slots through the cache writer."""
        real_groups = [g for g in range(len(self.groups)) if self.group_data[g] is not None]
        real_slots = {self.ids.index(self.groups[g][0]) for g in real_groups}
        synthetic = [slot for slot in range(self.cache_layers) if slot not in real_slots]
        if distinct:
            for slot in synthetic:
                self._fill_bank_a_synthetic([slot], seed=1000 + slot * FILL_VARIANTS, shard=True)
        else:
            self._fill_bank_a_synthetic(synthetic)
        for g in real_groups:
            self._fill_bank_a_real(g)

    def _fill_bank_a_synthetic(self, slots, *, seed=1000, shard=False) -> None:
        """Fill the selected slots through the normal cache write path."""
        if not slots:
            return
        variants = [self._packed_rows(seed + v, shard=shard) for v in range(FILL_VARIANTS)]
        for c in range(self.capacity // CHUNK_TOKENS):
            self._write_chunk(variants[c % FILL_VARIANTS], c * CHUNK_TOKENS, slots)
        free(variants)

    def _fill_bank_a_real(self, group: int) -> None:
        """Keep the actual pass-1 route record. Copy raw indices only for the row-count report."""
        layer = self.groups[group][0]
        data = self.group_data[group]
        slot = self.ids.index(layer)
        mla = ttMLA(
            self.config,
            self._pass1_weights[layer],
            self.mesh,
            layer_idx=layer,
            **self.common,
        )
        # A later indexer invalidates the address cache. Its record must not overwrite this one.
        mla._dispatch_plan_slot = self.mla_by_layer[layer]._dispatch_plan_slot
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
        self.plans[group] = mla._sparse_dispatch_plan(idx, self.prior, None)
        assert self.plans[group].sp_axis is not None, "pass 1 must have recorded the KV routes"
        self.topks[group] = ttnn.clone(idx)
        free([x, idx])
        ttnn.synchronize_device(self.mesh)
        mla._dispatch.invalidate()
        free(index_cache)
        del mla
        gc.collect()

    def reset_saved_kv(self) -> None:
        """Rewind the synthetic per-layer rings without allocating while a trace is live."""
        if self.prefix is not None:
            reset_rows(self.window.saved_kv, self.prefix)

    def forward(self, layer: int, *, presend: bool = True) -> ttnn.Tensor:
        """Standalone joint-plan reference used by the dispatch tests."""
        mla = self.mla_by_layer[layer]
        group = self.group_of[layer]
        return mla.forward(
            self.hidden,
            self.rope,
            self.cache,
            cache_layer_idx=self.ids.index(layer),
            cache_user_id=0,
            indexer_indices=self.topks[group],
            metadata=self.metadata,
            attention=Pass2Attention(mla, index_set=group),
            next_step=PresendStep(layer_offset=1) if presend and self.group_of.get(layer + 1) == group else None,
        )

    def _record_routes(self):
        """Synthetic and staged top-k inputs skip pass 1. Record their routes once before timing."""
        for group, layers in enumerate(self.groups):
            if group in self.plans:
                continue
            mla = self.mla_by_layer[layers[0]]
            mla._dispatch.invalidate()
            plan = mla._sparse_dispatch_plan(self.topks[group], self.prior, self.metadata)
            slot = mla._sparse_dispatch_slot_kwargs(self.cache.storage, self.ids.index(layers[0]), self.metadata)
            mla._kv_send(self.cache.storage, mla._pass2_buffer(0), plan, SparseKvDispatchPart.PREFIX, slot)
            self.plans[group] = plan

    def _bank_a(self, layer):
        slot = self.ids.index(layer)
        return BankA(self.plans[self.group_of[layer]], slot, 0 if slot % 2 == 0 else None)

    def _run_layer(self, layer, incoming, outgoing, *, transformer_block=False):
        mla = self.mla_by_layer[layer]
        kwargs = dict(
            cache_layer_idx=incoming.cache_layer_idx,
            cache_user_id=0,
            indexer_indices=incoming.plan.compact_indices,
            metadata=self.metadata,
            attention=Pass2Attention(
                mla,
                index_set=incoming.plan.generation,
                bank_a=incoming,
                window_prepared=layer != self.ids[0],
                prepare_next=outgoing is not None,
            ),
            next_step=outgoing,
        )
        if transformer_block:
            out, _ = self.transformer_blocks[layer].forward(self.hidden_raw, self.rope, self.cache, **kwargs)
            return out
        return mla.forward(self.hidden, self.rope, self.cache, **kwargs)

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
        """Run predecessors once. Only the window tail changes when repeating the same consumer."""
        self._record_routes()
        first = self.ids[0]
        layer = {
            "first_full": first,
            "shared_presend": first + 1,
            "shared_last": first + 1,  # Same follower weights, terminal schedule.
            "boundary": self.groups[0][-1],
            "full": self.groups[-1][0],
        }[role]
        self.reset_saved_kv()
        incoming = self._bank_a(first)
        # The last pass-1 layer seeds the first pass-2 bank A across the gate.
        incoming.presend(self.mla_by_layer[first], self.cache, 0, self.metadata)()
        for prev in range(first, layer):
            target = self._bank_a(prev + 1)
            free(self._run_layer(prev, incoming, target))
            incoming = target
        assert incoming.sent
        outgoing = None if role == "shared_last" else self._bank_a(layer + 1)
        if outgoing:
            assert (outgoing.plan is not incoming.plan) == (role == "boundary")
        mla = self.mla_by_layer[layer]

        def prepare():
            self.reset_saved_kv()
            if layer != first:
                self.window.restore(self.metadata, layer - self.config.loop_first_layer)
            if role == "full":
                # The previous group owns the joint buffer on entry to a new group.
                mla._two_bank.drop_joint()

        def step():
            return self._run_layer(layer, incoming, outgoing, transformer_block=transformer_block)

        sequential = self._check_production_path(role, layer, step, outgoing)
        if layer != first:
            prepare()
            fresh = step()
            for chip, (a, b) in enumerate(zip(_device_tensors(sequential), _device_tensors(fresh), strict=True)):
                assert torch.equal(a, b), (role, chip, "rewound vs sequential")
            free(fresh)
        free(sequential)
        return prepare, step

    def _check_production_path(self, role: str, layer: int, step, outgoing) -> ttnn.Tensor:
        """Check the window dispatch and the successor's exact physical plan before timing."""
        part = SparseKvDispatchPart
        mla = self.mla_by_layer[layer]
        index = mla._two_bank
        send, joint_for = mla._kv_send, index.joint_for
        parts, built = [], []

        def recording_send(storage, output, plan, part, slot):
            if part == SparseKvDispatchPart.ALL:
                assert outgoing is not None and plan is outgoing.plan and plan.sp_axis is not None
                assert storage is self.cache.storage
                assert slot["batch_slot_layer_idx"] == outgoing.cache_layer_idx
                assert output.buffer_address() == mla._pass2_buffer(outgoing.parity).buffer_address()
            else:
                assert plan is index._chunk.window_plan
            parts.append(part)
            return send(storage, output, plan, part, slot)

        def recording_joint_for(index_set, topk_indices):
            joint, was_built = joint_for(index_set, topk_indices)
            built.append(was_built)
            return joint, was_built

        builds = mla._dispatch.builds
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
        assert mla._dispatch.builds - builds == int(role == "first_full"), role
        assert outgoing is None or outgoing.sent
        expected_cores = mla._dispatch_cores if outgoing else None
        assert write.call_args.kwargs["sub_core_grids"] == expected_cores, role
        mode = ttnn.experimental.WindowTransfer
        local = layer - self.config.loop_first_layer
        expected = [(local, mode.RESTORE)] if role == "first_full" else []
        expected.append((local, mode.SAVE if role == "shared_last" else mode.SAVE_RESTORE))
        assert [(call.kwargs["layer"], call.kwargs["mode"]) for call in transfer.call_args_list] == expected, role
        assert start_chunk.call_count == int(role == "first_full"), f"{role}: {start_chunk.call_count} chunk starts"
        print(f"production path {role} (layer {layer}): sends {parts}, joint list built {built}")
        assert parts == ([part.REST, part.ALL] if outgoing else [part.REST]), role
        assert built == [role in ("first_full", "full")], role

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
        self.plans.clear()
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

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared setup of the GLM-5.4 two-bank perf tests, as tests/sparse_mla/perf_cases.py is GLM-5.3's:
``TwoBankSparseSdpaPerfCase`` (the two-bank loop layers over one cache slot of bank A plus the window ring, with their
top-k sets) and its builder ``build_two_bank_sparse_sdpa_perf_case``, the synthetic top-k (``synthetic_topk``), the top-k
layout helpers (``topk_to_device`` / ``topk_from_device``), the scenario constants (``PRIOR_SCENARIO``,
``GATED_SCENARIOS``) and the 8x4 torus-xy mesh parameters (``_mesh_params``).

Used by test_glm54_two_bank_mla_perf.py (MLA-level tests, whose docstring says how bank A is filled per case),
test_glm54_two_bank_index_perf.py (index build), test_glm54_two_bank_layer_perf.py (decoder layer),
and test_glm54_two_bank_dispatch.py.
"""

import functools
import gc
import time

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
    REAL_DATA_LAYERS,
    SCENARIO_CACHE_TOKENS,
    RealData,
    chunk_topk,
    fill_prefix,
    prefix_chunk_input,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import REAL_GATED
from models.demos.deepseek_v3_d_p.tt.glm54.mla import TtGlm54LoopMLA
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import PresendStep, SparseKvDispatchPart
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import RING_PERIOD_CHUNKS, WINDOW_FORMATS, pass2_kv_cache_seq_len
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

SENTINEL = 0xFFFFFFFF
FIRST_GROUP = (1, 2)  # the first top-k group: L1 full (owns the set), L2 shared (reuses it, pass1_index_set)
SECOND_GROUP = (3, 4)  # the second group (the reduced config's second_group): L3 full, L4 shared
LOOP_LAYERS = FIRST_GROUP  # the first group: the layers of the first_full / shared roles and of the dispatch test
CACHE_LAYERS = 5  # four loop layers' slots and one spare past them (the cache every case allocates, two groups or not)
KV_FORMAT = "scaled_fp8"
FILL_VARIANTS = 4  # distinct seeded chunks the bank A fill cycles through
# Prior KV in bank A (whole chunks) -> scenario name: GLM-5.3's warm and long (SCENARIO_CACHE_TOKENS), the other depths
# "prior<N>", report only. GLM_1M_START + one chunk is SC4's 1,044,480-token request.
PRIOR_SCENARIO = dict(
    sorted(
        (
            {tokens: name for name, tokens in SCENARIO_CACHE_TOKENS.items()}
            | {p: f"prior{p}" for p in (0, 102_400, 256_000, GLM_1M_START)}
        ).items()
    )
)
PRIOR_KV = list(PRIOR_SCENARIO)
# The gated scenarios, as GLM-5.3's: warm, long, and the real prompt at REAL_GATED (L58 median, L42 max).
GATED_SCENARIOS = frozenset(
    list(SCENARIO_CACHE_TOKENS) + [f"real_{layer}_{data}" for layer in REAL_DATA_LAYERS for data in REAL_GATED]
)
ROLES = ("first_full", "shared")


# Synthetic top-k profiles, calibrated on the GLM-5.3 1M request's real top-k (kv_dispatch_test_data.glm_1m_topk, rows of
# the last 5,120-token chunk, per chip of an 8x4 mesh: 160 query rows x 2,048 entries):
#   median: layer 14: 7.6k-9.5k distinct rows per chip (mean 8.3k), 47% of the entries in the chunk itself;
#   max:    layer 62: 35k-55k distinct rows per chip (mean 46.5k), 18% in the chunk.
# chunk: fraction of a row's entries drawn from the chunk's own rows [start, p]; rand: of the rest, the fraction drawn
# uniformly from all history; the remainder come from a per-set "hot" pool of ``hot`` history rows shared by every query
# row, which sets the number of distinct rows. (Seeded: a profile and a seed give the same set.)
TOPK_PROFILES = {
    "median": dict(chunk=0.5, rand=0.0, hot=5500),
    "max": dict(chunk=0.18, rand=0.02, hot=38000),
}


def synthetic_topk(start: int, sp: int, tp: int, rows: int, topk: int, profile: str, seed: int) -> np.ndarray:
    """A causal synthetic first-pass (indexer) top-k set for the chunk at ``start``: uint32 [sp, tp, rows, topk], chip (s, t)'s query
    row r at position p of the rotated layout (``rotated_chunk_positions``) holding min(topk, p + 1) distinct positions
    <= p (ascending) then sentinels, as the indexer's. Statistics: ``TOPK_PROFILES``."""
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


def _scalar(mesh_device, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device_tensors(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ttnn.from_device(t))]


def two_bank_config(capacity: int, layer_ids=FIRST_GROUP):
    """The hf config of a two-bank stage over ``layer_ids`` (the loop layers, in order: a full layer then its shared ones,
    per top-k group). Ids up to 4 are the reduced stack's (``glm54_reduced_config(second_group=True)``: L1 full, L2
    shared, L3 full, L4 shared). Real layer ids (a pretrained layer whose weights live under its own number) take the
    GLM-5.4 config with the stage's layers marked full / shared and the loop spanning them."""
    if max(layer_ids) <= 4:
        return glm54_reduced_config(capacity, second_group=True)
    config = glm_5_4_hf_config(capacity)
    types = list(config.indexer_types)
    for layer, kind in zip(layer_ids, ("full", "shared", "full", "shared")):
        types[layer] = kind
    config.indexer_types = types
    config.loop_first_layer, config.loop_last_layer = layer_ids[0], layer_ids[-1]
    return config


def _flat_chip_order(sp: int, start: int) -> torch.Tensor:
    """Natural-row index (within the chunk) of every row of the chunk's rotated SP layout, chip-major."""
    return torch.tensor(rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp)).flatten() - start


def natural_from_chips(per_chip: np.ndarray, start: int, sp: int) -> np.ndarray:
    """The chunk's top-k in natural row order, [CHUNK_TOKENS, topk] int32, from the chips' ``per_chip`` [sp, tp, rows, topk]
    (chip (s, t) query row r is the rotated-layout position ``rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp)[s][t * rows
    + r]``)."""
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
    """Inverse of ``natural_from_chips``: uint32 [sp, tp, rows, topk] (the injected top-k's layout)."""
    rows = CHUNK_TOKENS // (sp * tp)
    positions = np.array(rotated_chunk_positions(start, sp, CHUNK_TOKENS // sp)) - start
    return np.stack(
        [np.stack([natural[positions[s][t * rows : (t + 1) * rows]] for t in range(tp)]) for s in range(sp)]
    ).view(np.uint32)


def topk_to_device(mesh_device, natural: np.ndarray, start: int) -> ttnn.Tensor:
    """A chunk's top-k in natural row order ([CHUNK_TOKENS, topk] int32 bits) as the per-chip uint32 tensor the two-bank layers
    take: chip (s, t) holds the rows at its rotated positions."""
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
    """Inverse of ``topk_to_device``: the per-chip top-k as natural-row-order [CHUNK_TOKENS, topk] int32 bits."""
    host = ttnn.to_torch(
        topk, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(0, 1), mesh_shape=tuple(mesh_device.shape))
    )
    per_chip = host.to(torch.int64).numpy().astype(np.uint32).view(np.int32)
    return natural_from_chips(per_chip, start, mesh_device.shape[SP_AXIS])


class TwoBankSparseSdpaPerfCase:
    """Two-bank loop layers (``TtGlm54LoopMLA``) over one cache of one user slot at ``prior`` bank-A positions: the first
    top-k group (``layer_ids`` = its full and shared layer, ``FIRST_GROUP``), or two groups (four ids: the second group's
    full layer is the ``full`` role, a full layer that is not the first of the loop). The GLM-5.4 counterpart of
    perf_cases.py's ``SparsePerfCase``; build it with ``build_two_bank_sparse_sdpa_perf_case``.

    Set up as GLM-5.3 sets up its cases (``tests/sparse_mla/perf_cases.py``). Bank A (``_fill_bank_a``): in a group with
    real data the full layer's slot is filled by that layer's pass 1, run for real as ``fill_prefix`` runs it on real
    data (full forwards, with the indexer and its index key cache) over the captured input of every chunk before the
    timed one, then one pass-1 forward at the timed chunk that writes the chunk's own bank-A rows and returns the
    group's top-k (``return_indexer_indices``, as perf_cases.py does). The shared layer's slot is left as the cache was
    allocated (zeros), as GLM-5.3 leaves its shared layer's cache on real data. Every other slot (synthetic depths, the
    1M staged top-k, the spare slot) holds seeded synthetic rows: about 200 forwards per layer per case is not
    affordable at 1M, and no real input exists past 517k. The window ring and the input of the layers without real data
    are seeded synthetic. The top-k comes from one of

    * ``topk_profile`` (default): a seeded synthetic set, ``synthetic_topk``;
    * ``staged_topk_layer`` (14 or 62): the staged real top-k of that GLM-5.3 layer for the 1M request's last chunk
      (kv_dispatch_test_data.glm_1m_topk), over a seeded synthetic input and weights;
    * ``real_data`` (a ``RealData`` full layer of the GLM-5.3 real prompt, as tests/sparse_mla/test_sparse_mla_perf.py's
      real-data gate uses): the layer's real top-k from its pass 1 above, and its pretrained weights for the first
      group's full layer (the pass-1 layer and the two-bank layer take the same weights); the two-bank input is the
      captured layer input of the timed chunk (the loop's real two-bank input, pass 1's output after the gate, is not
      captured).
    * ``second_real_data`` (four ids): the same for the second group's full layer, which is the one the timed
      ``full`` role runs, so its input is the timed chunk's.

    The weights of every layer that has no real data are seeded random (no indexer runs in two-bank layers).
    ``layer_factory``
    (``(layer, mla weights, stage) -> (mla, block or None)``) builds a layer other than as a bare ``TtGlm54LoopMLA``: the
    layer tests build a ``TtPrefillBlock`` around it (``blocks``); ``hidden_raw`` is then the block's input."""

    def __init__(
        self,
        mesh_device,
        prior: int,
        topk_profile: str = "median",
        real_data: RealData | None = None,
        staged_topk_layer: int | None = None,
        *,
        layer_ids=FIRST_GROUP,
        second_real_data: RealData | None = None,
        layer_factory=None,
        raw_input: bool = False,
    ):
        self.mesh, self.prior, self.profile = mesh_device, prior, topk_profile
        self.real, self.second_real = real_data, second_real_data
        self.staged_layer = staged_topk_layer
        self.ids = tuple(layer_ids)
        assert len(self.ids) in (2, 4), self.ids
        self.groups = [self.ids[i : i + 2] for i in range(0, len(self.ids), 2)]
        self.group_of = {layer: g for g, group in enumerate(self.groups) for layer in group}
        self.timed_group = len(self.groups) - 1  # the group of the layer a role times last
        if staged_topk_layer is not None:
            assert real_data is None and prior == GLM_1M_START, "the staged 1M top-k is the last chunk of the request"
            self.profile = f"GLM-5.3 1M L{staged_topk_layer}"
        if real_data is not None:
            self.profile = f"real {real_data.layer}" + (f", {second_real_data.layer}" if second_real_data else "")
        assert (second_real_data is None) or len(self.ids) == 4
        self.sp, self.tp = mesh_device.shape[SP_AXIS], mesh_device.shape[TP_AXIS]
        self.max_positions = prior + CHUNK_TOKENS  # bank A: the prior chunks and the timed chunk's own first-pass rows
        self.capacity = pass2_kv_cache_seq_len(self.max_positions, CHUNK_TOKENS)
        self.ring_base = self.max_positions
        self.config = two_bank_config(self.capacity, self.ids)
        self.kv_format = WINDOW_FORMATS[KV_FORMAT]
        self.config.loop_window_format = KV_FORMAT
        self.cache_layers = CACHE_LAYERS
        topology = per_axis_topology(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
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
        self.p2 = stage_config(self.config, (2,))  # G2's map: the loop layers shared
        self.group_data = [real_data, second_real_data][: len(self.groups)]
        weights = {L: glm_random_mla_weights(self.config, L, GLM54_SYNTHETIC_SEED) for L in self.ids}
        for group, data in zip(self.groups, self.group_data):
            if data is not None:
                weights[group[0]] = data.weights(self.config)
        factory = layer_factory or (
            lambda layer, w, stage: (
                TtGlm54LoopMLA(stage.p2, w, mesh_device, layer_idx=layer, **stage.common),
                None,
            )
        )
        self.layers, self.blocks = {}, {}
        for layer in self.ids:
            self.layers[layer], block = factory(layer, weights[layer], self)
            if block is not None:
                self.blocks[layer] = block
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
        self.metadata = [_scalar(mesh_device, v) for v in (0, prior, prior + CHUNK_TOKENS)]
        self.index_sets = {
            g: g for g in range(len(self.groups))
        }  # a group's top-k set number, its key in the held list
        self.topk_rows = tuple(self.layers[self.ids[0]].indexer_indices_shape()[2:])
        self.topks = {g: self._make_topk(g) for g, data in enumerate(self.group_data) if data is None}
        self.pass1_natural = {}  # a real group's pass-1 top-k, natural row order [CHUNK_TOKENS, topk] int32
        self._pass1_weights = {group[0]: weights[group[0]] for group, data in zip(self.groups, self.group_data) if data}
        timed_data = self.group_data[self.timed_group]
        if timed_data is None:
            g = torch.Generator().manual_seed(4242)
            self.hidden = self._to_device(torch.randn(1, 1, CHUNK_TOKENS, self.config.hidden_size, generator=g))
        else:
            self.hidden = self._chunk_input(timed_data, prior)
        self.hidden_raw = self._raw_chunk_input(timed_data, prior) if raw_input else None
        t0 = time.perf_counter()
        self._fill_bank_a()
        self._fill_ring()
        ttnn.synchronize_device(mesh_device)
        self._pass1_weights = None
        print(f"two-bank case bank A fill: {time.perf_counter() - t0:.1f} s ({self.profile})")

    @property
    def topk(self) -> ttnn.Tensor:
        """The timed group's top-k set."""
        return self.topks[self.timed_group]

    def _make_topk(self, group: int) -> ttnn.Tensor:
        """A group without real data's top-k set: the staged 1M one, or a seeded synthetic one."""
        rows, topk = self.topk_rows
        if self.staged_layer is not None:
            # staged in the chunk's natural row order; chip (s, t) holds the rows at its rotated positions
            return topk_to_device(
                self.mesh, glm_1m_topk(self.staged_layer).reshape(CHUNK_TOKENS, topk).astype(np.int32), self.prior
            )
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
        """The real prompt's layer input (normalized as the layer's attention reads it) of the chunk at ``start``:
        GLM-5.3's ``prefix_chunk_input``. Its plain SP shard is the device's rotated layout here, since every chunk
        starts on a whole chunk (``rotated_chunk_positions`` is then the natural order)."""
        assert start % CHUNK_TOKENS == 0, start
        return prefix_chunk_input(
            self.mesh, self.config, start, chunk=CHUNK_TOKENS, shard_dims=self.shard_dims, real_data=data
        )

    def _raw_chunk_input(self, data: RealData | None, start: int) -> ttnn.Tensor:
        """The captured decoder input (the previous layer's output, before the layer's input norm) of the chunk, rotated:
        what a ``TtPrefillBlock`` takes."""
        assert data is not None, "a block's input is the real prompt's captured layer input"
        h = read_sharded_rows(data.captured, data.captured.name, start, start + CHUNK_TOKENS)
        return self._to_device(h.reshape(1, 1, CHUNK_TOKENS, -1)[:, :, _flat_chip_order(self.sp, start)])

    def distinct_rows_chip0(self, group: int | None = None) -> int:
        """Distinct historical bank-A rows (positions before the chunk) chip 0's top-k lists name: what the dispatch moves."""
        topk = self.topks[self.timed_group if group is None else group]
        host = ttnn.to_torch(ttnn.get_device_tensors(topk)[0]).to(torch.int64) & 0xFFFFFFFF
        return int(host[(host < self.prior)].unique().numel())

    def _packed_rows(self, seed: int) -> ttnn.Tensor:
        """One chunk's per-chip rows of the cache (160 rows of scaled FP8), seeded, every chip writing the same ones."""
        storage = self.cache.storage
        rows = seeded_kvpe_cache(
            self.mesh,
            1,
            CHUNK_TOKENS // (self.sp * self.tp),
            "fp8",
            ttnn.ReplicateTensorToMesh(self.mesh),
            seed,
        )
        rows.update_tensor_topology(storage.tensor_topology())  # each chip writes its own rows of the chunk
        return rows

    def _write_chunk(self, rows: ttnn.Tensor, start: int, layers=None) -> None:
        for layer in range(self.cache_layers) if layers is None else layers:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                self.cache.storage,
                rows,
                slot_idx=0,
                layer_idx=layer,
                num_layers=self.cache_layers,
                kv_actual_global=start,
                cluster_axis=None,
            )

    def _fill_bank_a(self) -> None:
        """Bank A (positions [0, prior + chunk) of every layer slot). In a group that has real data (``real_data`` /
        ``second_real_data``) the full layer's slot is filled by its pass 1 over the captured prompt, which also gives
        the group's top-k (``_fill_bank_a_real``), and the shared layer's slot is left as the cache was allocated
        (zeros), as GLM-5.3 leaves its shared layer's cache on real data. Every other slot (the groups without real
        data, the spare slot) is seeded synthetic (``_fill_bank_a_synthetic``)."""
        real_groups = [g for g in range(len(self.groups)) if self.group_data[g] is not None]
        real_slots = {self.ids.index(layer) for g in real_groups for layer in self.groups[g]}
        self._fill_bank_a_synthetic([slot for slot in range(self.cache_layers) if slot not in real_slots])
        for g in real_groups:
            self.pass1_natural[g] = self._fill_bank_a_real(self.groups[g][0], self.group_data[g])
            self.topks[g] = topk_to_device(self.mesh, self.pass1_natural[g], self.prior)

    def _fill_bank_a_synthetic(self, slots) -> None:
        """Seeded synthetic scaled-FP8 rows in every position of bank A of ``slots``, by the cache's own chunk write."""
        if not slots:
            return
        variants = [self._packed_rows(1000 + v) for v in range(FILL_VARIANTS)]
        for c in range(self.max_positions // CHUNK_TOKENS):
            self._write_chunk(variants[c % FILL_VARIANTS], c * CHUNK_TOKENS, slots)
        free(variants)

    def _fill_bank_a_real(self, layer: int, data: RealData) -> np.ndarray:
        """Pass 1 of a full layer, as GLM-5.3's real-data case runs it, with its code (perf_cases.py's ``fill_prefix``
        over ``prefix_chunk_input``, then ``chunk_topk``, the forward that returns the indexer's indices): a ``ttMLA``
        full layer with the indexer (``self.config`` marks ``layer`` full) and the same weights as the two-bank layer,
        writing into the layer's slot of the case's cache, with its own index key cache. One full forward per chunk of
        the captured prompt before the timed one, then one at the timed chunk (whose bank-A rows pass 1 writes before
        pass 2 runs) that returns the top-k. Returns that top-k in natural row order [CHUNK_TOKENS, topk] int32. The pass-1
        layer and its index cache are freed after."""
        slot = self.ids.index(layer)
        # first_layer_idx such that the layer's stage-local slot is its slot here: its pre-send for the next (shared)
        # layer, which the full layer of a GLM-5.3 stage makes, then goes to the next slot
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
            mla._dispatch.invalidate()  # no plan or pre-send record of pass 1 reaches the two-bank layers
        free(index_cache)
        del mla
        gc.collect()
        return natural

    def _fill_ring(self) -> None:
        """The previous chunk's two-bank rows at their canonical ring rows (none before the first chunk)."""
        if not self.prior:
            return
        period = RING_PERIOD_CHUNKS * CHUNK_TOKENS
        rows = self._packed_rows(2000)
        self._write_chunk(rows, self.ring_base + period + (self.prior - CHUNK_TOKENS) % period)
        free(rows)

    def _step_kwargs(self, layer: int, presend: bool):
        """What a two-bank layer's forward takes, MLA or block: the group's top-k set, the metadata path (as traced), the
        attention core and the pre-send (a group's first layer pre-sends the next layer's bank-A rows; the last layer of a
        group, whose next layer reads another set, pre-sends nothing)."""
        group = self.group_of[layer]
        presend = presend and layer == self.groups[group][0]
        return dict(
            cache_layer_idx=self.ids.index(layer),
            cache_user_id=0,
            indexer_indices=self.topks[group],
            metadata=self.metadata,
            attention=functools.partial(self.layers[layer].pass2_attention, index_set=self.index_sets[group]),
            next_step=PresendStep(layer_offset=1) if presend else None,
        )

    def forward(self, layer: int, *, presend: bool = True) -> ttnn.Tensor:
        """One two-bank layer's MLA forward on the chunk (metadata path, as traced)."""
        return self.layers[layer].forward(self.hidden, self.rope, self.cache, **self._step_kwargs(layer, presend))

    def forward_block(self, layer: int, *, presend: bool = True) -> ttnn.Tensor:
        """One two-bank decoder layer (``TtPrefillBlock``, built by ``layer_factory``) on the chunk's captured input."""
        out, _ = self.blocks[layer].forward(self.hidden_raw, self.rope, self.cache, **self._step_kwargs(layer, presend))
        return out

    def role_steps(self, role: str, level: str = "mla"):
        """The timed step of a layer role at ``level`` ("mla": the MLA alone; "layer": the decoder block), set up as
        GLM-5.3 sets up its shared layer (perf_cases.py: the full layer runs once at setup, and its pre-send record is
        restored on the host before every timed forward; the previous layer is not re-run). The host state a role
        consumes is restored inside the step, so it holds for every eager call and for the trace's capture alike:

        * ``first_full``: none (it starts the chunk, builds its set's joint list and dispatches ALL).
        * ``shared``: the first layer runs once here (builds the set's joint list, which stays held, and pre-sends the
          shared layer's bank-A rows); its pre-send record for the shared layer is saved and written back before every
          call, so the shared layer reuses the list and the plan and dispatches only the REST.
        * ``full``: the first group's two layers run once here; before every call no joint list is held (so
          its set's list is built and the planner's cached plan dropped, as after the other group in production) and
          no pre-send record waits for it (in production the previous layer is in the other group and pre-sends
          nothing to it), so it dispatches ALL.

        One eager call is checked to take that path (``_check_production_path``) before the step is returned."""
        run = self.forward if level == "mla" else self.forward_block
        first, shared = self.ids[:2]
        if role == "first_full":
            step = lambda: run(first)  # noqa: E731
        elif role == "shared":
            free(self.forward(first))
            ttnn.synchronize_device(self.mesh)
            mla = self.layers[shared]
            entry = mla._dispatch.prefetched[mla.layer_idx]

            def step():
                mla._dispatch.prefetched[mla.layer_idx] = entry
                return run(shared)

        else:
            assert role == "full" and len(self.ids) == 4, role
            free(self.forward(first))
            free(self.forward(shared))
            ttnn.synchronize_device(self.mesh)
            layer = self.ids[2]
            mla = self.layers[layer]

            def step():
                index = mla._two_bank
                if index._joint is not None:  # the held list: the other set's, or this layer's from its last call
                    ttnn.deallocate(index._joint[1])
                    index._joint = None
                mla._dispatch.prefetched.pop(mla.layer_idx, None)
                return run(layer)

        self._check_production_path(role, step)
        return step

    def _check_production_path(self, role: str, step) -> None:
        """One eager call of ``step`` takes the production path of ``role``: the layer's own dispatch part (the first
        send of its forward; a pre-send it makes for the next layer comes after) and whether it built its joint list.
        first_full: ALL, built; shared: REST (it consumed the pre-send record), reused; full: ALL, built."""
        layer = {"first_full": self.ids[0], "shared": self.ids[1], "full": self.ids[-2]}[role]
        want = {
            "first_full": (SparseKvDispatchPart.ALL, True),
            "shared": (SparseKvDispatchPart.REST, False),
            "full": (SparseKvDispatchPart.ALL, True),
        }[role]
        mla = self.layers[layer]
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

        mla._kv_send, index.joint_for = recording_send, recording_joint_for
        try:
            free(step())
            ttnn.synchronize_device(self.mesh)
        finally:
            del mla._kv_send, index.joint_for
        got = (parts[0] if parts else None, built[0] if len(built) == 1 else built)
        print(f"production path {role} (layer {layer}): dispatch {got[0]}, joint list built {got[1]}, sends {parts}")
        assert got == want, f"{role}: dispatch / joint list built {got}, production takes {want}"

    def attach(self, controller) -> None:
        """Layers that pre-send load a sub-device manager mid-forward: the trace controller must know them."""
        for mla in self.layers.values():
            mla.set_trace_controller(controller)

    def detach(self) -> None:
        self.attach(None)

    def free(self) -> None:
        free([*self.topks.values(), self.hidden, self.hidden_raw, *self.metadata, self.cache.storage])
        self.layers.clear()
        self.blocks.clear()
        gc.collect()


def build_two_bank_sparse_sdpa_perf_case(mesh_device, prior: int, **kwargs) -> TwoBankSparseSdpaPerfCase:
    """The two-bank case at ``prior`` bank-A positions, as perf_cases.py's ``build_sparse_perf_case`` builds GLM-5.3's;
    ``kwargs`` are ``TwoBankSparseSdpaPerfCase``'s (top-k source, layer ids, real data, layer factory)."""
    return TwoBankSparseSdpaPerfCase(mesh_device, prior, **kwargs)


def _mesh_params():
    return [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"),
                l1_small_size=GLM54Adapter.l1_small_size,
                trace_region_size=64 * 1024 * 1024,
            ),
            "glm_5_3",
            id="8x4-torus-xy",
            marks=[
                pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
                pytest.mark.skipif(BOX is None or BOX.name != "Galaxy", reason="the GLM-5.4 loop stage is Galaxy 8x4"),
            ],
        )
    ]

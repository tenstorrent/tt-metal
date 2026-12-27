# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sparse MLA perf and determinism cases: the box this host is (BOX), the gate cases and their device params
(gate_params), and one built layer with its caches (build_sparse_perf_case).

Boxes, from the device count and TT_MESH_GRAPH_DESC_PATH:
  * Galaxy: 8x4, SP=8 on mesh axis 0, torus XY, 5k chunks.
  * Galaxy 4x4: one 4x4 prefill stage on a tray half (tests/run_4x4_stage_tests.sh; [LINE, RING] descriptor): SP=4
    on mesh axis 0, TP=4 on the axis-1 ring (as the models' 4x4 stages), torus X, 2.5k chunks over the same 50k / 500k
    contexts.
  * Galaxy 4x4 subtorus: the same stage on the 16-chip subtorus (single_bh_galaxy_subtorus_xy4 descriptor; its header
    names the chips to make visible): rings on both axes, torus XY.
  * LoudBox: 2x4, SP on axis 0, Fabric2D (QuietBox 2x2 for the exploration matrix).
"""

import copy
import functools
import gc
import json
import os
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

import ttnn
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import random_mla_weights
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.reference import pretrained_mla_weights
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import token_hash
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    STAGE_4X4_TOPOLOGY,
    fabric2d_device_params,
    mesh_descriptor_topologies,
    model_fabric_payload,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import (
    dsa_row_counts,
    global_ids,
    selected_rows,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import detect_num_devices
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import make_hidden
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK as M5_CHUNK
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import num_full_indexer_layers
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3_1 import KimiK31Adapter
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCache,
    MlaKvCacheFormat,
    init_kvpe_cache,
    init_mla_kv_cache,
)
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

CI_RUN = os.environ.get("CI") == "true"
GALAXY_SP = 8
# Galaxy-global scenario sizes: a 5k chunk over a 50k (warm) or 500k (long) cache. A 4x4 stage runs 2.5k chunks.
CHUNK_TOKENS = 5120
STAGE_4X4_CHUNK_TOKENS = 2560
WARM_CACHE_TOKENS = 51200
LONG_CACHE_TOKENS = 512000
SCENARIO_CACHE_TOKENS = {"warm": WARM_CACHE_TOKENS, "long": LONG_CACHE_TOKENS}
# Gate cases: (variant, shared_layer). GLM-5.3 also gates a shared layer, which reuses a full layer's top-k and runs
# no indexer. Mistral Large 4 gates one full-indexer RoPE layer, on its own stage only (ML4_GATE_BOXES).
GATE_CASES = {
    "kimi_k3_1": ("kimi_k3_1", False),
    "glm_5_3": ("glm_5_3", False),
    "glm_5_3-no_indexer": ("glm_5_3", True),
    "mistral_large_4": ("mistral_large_4", False),
}
# Mistral Large 4 runs prefill on a 4x4 [LINE, RING] tray half with SP on the axis-0 line and TP on the ring
# (manifests/mistral_large_4_4x4.json), not the box's SP axis; its stage opens L1_SMALL at the model's size (sparse
# SDPA plans its KV staging from the free L1). ML4_PERF_LAYER: a full-indexer RoPE layer that owns its KV, followed by
# shared layers (16 -> 17, the indexer test's ML4 window), in a stage from the previous full layer (15), as GLM-5.3's.
ML4_GATE_BOXES = ("Galaxy 4x4",)
ML4_SP_AXIS = 0
ML4_PERF_LAYER = 16


def case_sp_axis(case_name: str) -> int:
    """The SP axis a gate case runs at on this box."""
    return ML4_SP_AXIS if case_name == "mistral_large_4" else BOX.sp_axis


# Real-data cases: GLM-5.3 full layers and Kimi-K3.1 DSA layers on a real prompt (the 1M golden trace's), rows
# [0, 517120); shorter caches read a prefix. GLM-5.3: from a Galaxy prefill's LayerOutputCapture
# (test_prefill_transformer_chunked.py).
REAL_DATA_TRACE = Path(
    os.environ.get(
        "GLM53_MLA_REAL_DATA_TRACE", Path(GLM53Adapter.prefill_trace_default).parent / "glm53-real-prompt-517k"
    )
)
# Order of the captured depths in Galaxy timing target tuples.
REAL_GATED = ("64k", "512k")
# name -> cache tokens; the timed chunk follows the cache.
REAL_DATA_CASES = {"64k": 61440, "128k": 128000, "256k": 256000, "512k": LONG_CACHE_TOKENS}
# The full layers whose top-k picks the median and the most distinct rows on this prompt. (The fewest, L2's, times like
# the median: its dispatch hides under sparse SDPA at every length.)
REAL_DATA_LAYERS = {"L58-median": 58, "L42-max": 42}
# Kimi-K3.1 DSA layers on the same prompt (InfiniteBench code_debug, rows [0, 517120)): each layer's attention input
# (the AttnRes output its attn_norm reads), from a Galaxy 8x4 prefill of the whole model (#67993). L11 selects the most
# distinct rows from 256K on; L31 sits at the middle rank at both 256K and 512K.
K31_REAL_DATA_TRACE = Path(KimiK31Adapter.prefill_trace_default).parents[1] / "k31-real-prompt-517k"
K31_REAL_DATA_LAYERS = {"L31-median": 31, "L11-max": 11}
# Flash uses the same code_debug prompt and ranks layers by distinct historical rows per chip.
M5_REAL_DATA_LAYERS = {"L23-median": 23, "L32-max": 32}


def _glm53_checkpoint() -> Path:
    """The GLM-5.3 HF checkpoint, resolved as the prefill runner does."""
    return Path(
        os.environ.get(GLM53Adapter.env_var) or os.environ.get("PREFILL_HF_MODEL") or GLM53Adapter.hf_model_default
    )


@dataclass(frozen=True)
class RealData:
    """A GLM-5.3 full layer on the real prompt: its pretrained weights, and its input (the previous layer's captured
    output, normalized by the layer's input RMSNorm)."""

    layer: int
    trace_dir: Path = REAL_DATA_TRACE
    checkpoint: Path = field(default_factory=_glm53_checkpoint)

    @property
    def captured(self) -> Path:
        return self.trace_dir / "decoder_io" / f"decoder_output_layer_{self.layer - 1}"

    def missing(self) -> str | None:
        """Why this machine can't run it, or None."""
        if not self.captured.exists():
            return f"real-data capture {self.captured} not found"
        if not (self.checkpoint / "model.safetensors.index.json").exists():
            return f"GLM-5.3 checkpoint {self.checkpoint} not found"
        return None

    def weights(self, config) -> dict:
        return pretrained_mla_weights(
            config, layer=self.layer, checkpoint_path=self._shards(f"model.layers.{self.layer}.self_attn.")
        )

    def layer_input(self, config, start: int, end: int) -> torch.Tensor:
        """Rows [start, end) of the layer's attention input, [1, 1, end - start, hidden] bf16."""
        h = read_sharded_rows(self.captured, self.captured.name, start, end)
        assert h.shape[0] == end - start, f"{self.captured} holds rows up to {start + h.shape[0]}, need {end}"
        return rms_norm(h, self._input_norm, config.rms_norm_eps).to(torch.bfloat16).reshape(1, 1, end - start, -1)

    @functools.cached_property
    def _weight_map(self) -> dict:
        return json.loads((self.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]

    def _shards(self, prefix: str) -> list[str]:
        return sorted({str(self.checkpoint / f) for k, f in self._weight_map.items() if k.startswith(prefix)})

    @functools.cached_property
    def _input_norm(self) -> torch.Tensor:
        key = f"model.layers.{self.layer}.input_layernorm.weight"
        with safe_open(self._shards(key)[0], framework="pt") as f:
            return f.get_tensor(key)


@dataclass(frozen=True)
class K31RealData:
    """A Kimi-K3.1 DSA layer on the real prompt: its pretrained weights, and its input (the captured attention input,
    normalized by the layer's attn_norm)."""

    layer: int
    trace_dir: Path = K31_REAL_DATA_TRACE
    checkpoint: Path = field(default_factory=lambda: KimiK31Adapter().moe_block_checkpoint())

    @property
    def captured(self) -> Path:
        return self.trace_dir / "decoder_io" / f"mla_attn_input_layer_{self.layer}"

    def missing(self) -> str | None:
        """Why this machine can't run it, or None."""
        if not self.captured.exists():
            return f"real-data capture {self.captured} not found"
        if not (self.checkpoint / "model.safetensors.index.json").exists():
            return f"Kimi-K3.1 checkpoint {self.checkpoint} not found"
        return None

    def weights(self, config) -> dict:
        from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import load_attention_weights

        return load_attention_weights(self.checkpoint, self.layer, model_cfg=KimiK31Config)["mla_weights"]

    def layer_input(self, config, start: int, end: int) -> torch.Tensor:
        """Rows [start, end) of the layer's attention input, [1, 1, end - start, hidden] bf16."""
        h = read_sharded_rows(self.captured, self.captured.name, start, end)
        assert h.shape[0] == end - start, f"{self.captured} holds rows up to {start + h.shape[0]}, need {end}"
        return rms_norm(h, self._attn_norm, config.rms_norm_eps).to(torch.bfloat16).reshape(1, 1, end - start, -1)

    @functools.cached_property
    def _attn_norm(self) -> torch.Tensor:
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import layer_prefix, load_tensors

        key = layer_prefix(self.checkpoint, self.layer) + "input_layernorm.weight"
        return load_tensors(self.checkpoint, {"w": key})["w"]


# Per model variant: its captured layers' loader and their names.
REAL_DATA = {"glm_5_3": (RealData, REAL_DATA_LAYERS), "kimi_k3_1": (K31RealData, K31_REAL_DATA_LAYERS)}


def real_data_for(variant_name: str, layer_name: str):
    """The real-data layer `layer_name` of a gate case's model."""
    loader, layers = REAL_DATA[variant_name]
    return loader(layers[layer_name])


@dataclass(frozen=True)
class PerfBox:
    """Where the gate runs: `name` keys the targets; meshes are (rows, cols), with SP on `sp_axis`."""

    name: str
    mesh: tuple[int, int]
    device_params: object
    sp_axis: int
    chunk: int
    # Box-local cache = Galaxy cache x cache_scale: LoudBox / QuietBox keep Galaxy's per-chip depth (SP/8); a 4x4
    # stage holds the whole context (1).
    cache_scale: Fraction

    @property
    def id(self) -> str:
        base, mesh = self.name.lower().replace(" ", "-"), f"{self.mesh[0]}x{self.mesh[1]}"
        return base if mesh in base else f"{base}-{mesh}"

    def cache_tokens(self, galaxy_cache: int) -> int:
        return int(galaxy_cache * self.cache_scale)


def _scaled_box(name, mesh, device_params):
    """An SP-on-axis-0 box with fewer chips than Galaxy, scaled to Galaxy's per-chip work."""
    sp = mesh[0]
    return PerfBox(name, mesh, device_params, 0, CHUNK_TOKENS * sp // GALAXY_SP, Fraction(sp, GALAXY_SP))


def _galaxy_box() -> PerfBox:
    """The Galaxy layout TT_MESH_GRAPH_DESC_PATH selects: a 4x4 stage or the full 8x4."""
    descriptor = os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    topologies = set(mesh_descriptor_topologies(descriptor)) if descriptor else set()
    if topologies == {STAGE_4X4_TOPOLOGY}:
        return PerfBox("Galaxy 4x4", (4, 4), torus_x_device_params, 0, STAGE_4X4_CHUNK_TOKENS, Fraction(1))
    if topologies == {("4", "4", "RING", "RING")}:
        return PerfBox("Galaxy 4x4 subtorus", (4, 4), torus_xy_device_params, 0, STAGE_4X4_CHUNK_TOKENS, Fraction(1))
    assert not any(t[:2] == ("4", "4") for t in topologies), f"{descriptor}: unsupported 4x4 layout {topologies}"
    return PerfBox("Galaxy", (8, 4), torus_xy_device_params, 0, CHUNK_TOKENS, Fraction(1))


def detect_box(num_devices: int, matrix: bool = False) -> PerfBox | None:
    if not ttnn.device.is_blackhole():  # DSA ops are Blackhole-only; an 8-chip Wormhole T3K is not a LoudBox
        return None
    if num_devices == 32:
        return _galaxy_box()
    if num_devices == 8:
        return _scaled_box("LoudBox", (2, 4), fabric2d_device_params)
    if num_devices == 4 and matrix:
        return _scaled_box("QuietBox", (2, 2), fabric2d_device_params)
    return None


@dataclass
class SparsePerfCase:
    mla: ttMLA
    x: ttnn.Tensor
    rope: dict
    kvpe_cache: MlaKvCache
    index_kv_cache: ttnn.Tensor | None
    cache_layer_idx: int
    # ShardTensor2dMesh dims of a chunk's input: sequence over SP, hidden over TP.
    input_shard_dims: tuple
    # A GLM-5.3 shared layer runs no indexer: it takes a full layer's top-k indices.
    indexer_indices: ttnn.Tensor | None = None
    # The previous layer's record of the prefix it sent for this layer (timed in the full-layer case).
    prefix_entry: tuple | None = None
    distinct_historical_rows_chip0: int | None = None
    # The trace-safe path's (slot, chunk start, chunk end) device scalars, when set (forwards read them on device).
    metadata: tuple | None = None

    def forward(self, start: int) -> ttnn.Tensor:
        """One chunk forward at `start`; the caller owns (and deallocates) the output."""
        if self.prefix_entry is not None:  # restored each forward, so this layer sends only the rest
            self.mla.tt_ccl.sparse_kv_dispatch_planner.prefetched[self.mla.layer_idx] = self.prefix_entry
        return self.mla.forward(
            self.x,
            self.rope,
            self.kvpe_cache,
            actual_start=start,
            cache_layer_idx=self.cache_layer_idx,
            index_kv_cache=self.index_kv_cache,
            indexer_indices=self.indexer_indices,
            metadata=self.metadata,
        )


def chunk_to_device(mesh_device, hidden: torch.Tensor, shard_dims) -> ttnn.Tensor:
    """Upload a bf16 chunk with sequence sharded over SP and hidden size over TP."""
    return ttnn.from_torch(
        hidden,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )


def prefix_chunk_input(
    mesh_device,
    config,
    start: int,
    *,
    chunk: int,
    shard_dims,
    real_data: "RealData | K31RealData | None" = None,
    prompt_direction: torch.Tensor | None = None,
) -> ttnn.Tensor:
    """Load normalized captured input or mix a shared prompt direction with seeded token noise."""
    if real_data is not None:
        return chunk_to_device(mesh_device, real_data.layer_input(config, start, start + chunk), shard_dims)
    generator = torch.Generator().manual_seed(1000 + start // chunk)
    hidden = torch.randn(1, 1, chunk, config.hidden_size, generator=generator)
    return chunk_to_device(
        mesh_device, hidden.add_(prompt_direction, alpha=2).mul_(5**-0.5).to(torch.bfloat16), shard_dims
    )


def fill_prefix(
    layer, kv_cache, slot, index_cache=None, *, rope, cache: int, chunk: int, chunk_input, force_kv_only=False
):
    """Fill the KV and index caches one chunk at a time. Synthetic runs can stop after the KV write."""
    for start in range(0, cache, chunk):
        hidden = chunk_input(start)
        out = layer.forward(
            hidden,
            rope,
            kv_cache,
            actual_start=start,
            cache_layer_idx=slot,
            index_kv_cache=index_cache,
            force_kv_only=force_kv_only,
        )
        if out is not None:
            ttnn.deallocate(out)
        ttnn.deallocate(hidden)


def chunk_topk(mla, x, rope, kv_cache, *, start: int, cache_layer_idx: int, index_kv_cache) -> ttnn.Tensor:
    """Run the full layer and free its output. The caller owns the returned top-k indices."""
    out, indices = mla.forward(
        x,
        rope,
        kv_cache,
        actual_start=start,
        cache_layer_idx=cache_layer_idx,
        index_kv_cache=index_kv_cache,
        return_indexer_indices=True,
    )
    ttnn.deallocate(out)
    return indices


def build_sparse_perf_case(
    mesh_device,
    variant,
    config_only,
    *,
    cache: int,
    chunk: int,
    topology,
    attn_mode: str = "sparse",
    kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
    tp_shard_kv: bool = True,
    shared_layer: bool = False,
    sp_axis: int = 0,
    real_data: RealData | K31RealData | None = None,
    fill_synthetic_prefix: bool = False,
) -> SparsePerfCase:
    """ttMLA, its caches and one chunk of input for forwards over a `cache + chunk` prefix.

    sparse: DSA indexer + sparse SDPA over `kv_cache_format`, caches SPxTP-sharded when `tp_shard_kv`.
    dense: the v3.1 baseline, no indexer, full-prefix ring MLA over the tiled BFP8 cache.
    GLM-5.3 sparse layers run inside a stage, as in the model: the full layer builds the dispatch plan and sends the
    next layer's prefix beside its sparse SDPA.
    shared_layer (GLM-5.3, sparse): the shared layer after it; it reuses the full layer's top-k, sends only the rest of
    its KV and sends the next layer's prefix beside its sparse SDPA.
    real_data (GLM-5.3 or Kimi-K3.1, sparse): that full (DSA) layer, with its pretrained weights on the real prompt, one
    forward per earlier chunk filling its caches, so its top-k (which a GLM-5.3 shared layer reuses) is the model's. The
    shared layer keeps random weights: it runs no indexer, so they don't change which rows it reads.
    fill_synthetic_prefix: fill the measured layer's KV and the full layer's index keys from seeded chunks before timing.
    """
    has_indexer = attn_mode == "sparse"
    tp_axis = 1 - sp_axis
    sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[tp_axis]
    kv_tp_axis = tp_axis if tp_shard_kv else None
    total = cache + chunk
    # The cold loop steps by `chunk`, and the indexed rope table needs total to be a whole number of chunks.
    assert cache % chunk == 0, f"cache {cache} must be a whole number of {chunk}-token chunks"
    assert total % sp == 0 and (total // sp) % 32 == 0, f"total {total} must be tile-aligned per SP={sp} chip"
    if tp_shard_kv:
        for name, n in (("cache", total), ("chunk", chunk)):
            assert (
                n % (sp * tp) == 0 and (n // (sp * tp)) % 32 == 0
            ), f"tp_shard_kv: {name} {n} must split into tile-aligned per-chip stripes over sp {sp} x tp {tp}"
    assert config_only.num_attention_heads % tp == 0 and config_only.index_n_heads % tp == 0, (
        f"{variant.name} heads (MLA={config_only.num_attention_heads}, index={config_only.index_n_heads}) "
        f"must be divisible by TP={tp}"
    )

    config = copy.deepcopy(config_only)
    config.max_seq_len = total
    full_indexer_layers = num_full_indexer_layers(config) if has_indexer else None
    index_cache_layers = 1
    mla_layer_idx, mla_layer_num, cache_layer_idx, first_layer_idx = 0, 1, 0, None
    assert real_data is None or has_indexer, f"real_data needs a sparse layer, got {variant.name} {attn_mode}"
    assert not fill_synthetic_prefix or (has_indexer and real_data is None)
    assert not shared_layer or full_indexer_layers, f"{variant.name} has no shared (indexer-reuse) layers"
    if full_indexer_layers:
        full_layer_indices = [i for i, mode in enumerate(config.indexer_types) if mode == "full"]
        assert len(full_layer_indices) == full_indexer_layers
        # GLM-5.3: a full layer (real_data's, else the last) in a stage from the previous full layer to its successor,
        # so the ring score reads a real index-K slot (1 of 2) and the layer sends its successor's prefix.
        if real_data:
            pos = full_layer_indices.index(real_data.layer)
        elif variant.name == "mistral_large_4":
            pos = full_layer_indices.index(ML4_PERF_LAYER)
        else:
            pos = len(full_layer_indices) - 1
        assert pos > 0, f"full layer {full_layer_indices[pos]} has no earlier full layer to start its stage"
        first_layer_idx, mla_layer_idx = full_layer_indices[pos - 1 : pos + 1]
        cache_layer_idx = mla_layer_idx - first_layer_idx
        mla_layer_num, index_cache_layers = cache_layer_idx + 2, 2
    # Kimi-K3.1: the last DSA layer's (real_data's) slot of a 24-slot cache.
    if variant.name == "kimi_k3_1" and has_indexer:
        mla_layer_ids = variant.model_config.mla_layer_ids()
        mla_layer_num, mla_layer_idx = len(mla_layer_ids), real_data.layer if real_data else mla_layer_ids[-1]
        cache_layer_idx = variant.model_config.mla_kv_slot(mla_layer_idx)
        index_cache_layers = mla_layer_num

    if variant.name == "mistral_large_4":
        assert not shared_layer and real_data is None and not fill_synthetic_prefix, "ML4: the full layer only"
        # ML4's attention at the model's width with synthetic weights (test_mistral_large_4_indexer's ML4 case);
        # imported here so that importing this module does not import a test module.
        from models.demos.deepseek_v3_d_p.tests.ml4_cases import ml4_layer_config_weights

        ml4_config, weights = ml4_layer_config_weights(mla_layer_idx)
        ml4_config.max_seq_len = total
        config = ml4_config
    else:
        weights = real_data.weights(config) if real_data else random_mla_weights(config)
    mla = ttMLA(
        config,
        dict(weights),
        mesh_device,
        topology=topology,
        layer_idx=mla_layer_idx,
        seq_len=total,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk,
        layer_num=mla_layer_num,
        first_layer_idx=first_layer_idx,
        has_indexer=has_indexer,
        sparse_kv_cache_format=kv_cache_format if has_indexer else MlaKvCacheFormat.BF16_RM,
    )
    rope = RotarySetup(config, mesh_device, sp_axis=sp_axis, is_balanced=False).get_rope_tensors_indexed(total, chunk)
    kvpe_cache = init_mla_kv_cache(
        cache_format=kv_cache_format if has_indexer else MlaKvCacheFormat.BFP8_TILE,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=total,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=mla_layer_num if has_indexer else 1,
        tp_axis=kv_tp_axis if has_indexer else None,
    )
    # The initial index-key contents determine which physical rows top-k will gather.
    index_kv_cache = None
    if has_indexer:
        index_kv_cache = init_kvpe_cache(
            kvpe_cache_head_dim=mla._indexer.index_args.index_head_dim,
            mesh_device=mesh_device,
            seq_len=total,
            mesh_shape=list(mesh_device.shape),
            sp_axis=sp_axis,
            num_kvpe_cache_layers=index_cache_layers,
            num_users=1,
            dtype=ttnn.bfloat8_b,
            tp_axis=kv_tp_axis,
        )
    shard_dims = [None, None]
    shard_dims[tp_axis], shard_dims[sp_axis] = -1, -2

    # A shared prompt direction mixed 2:1 with per-token noise reproduces the overlapping
    # top-k sets seen on the captured GLM prompt (#67278). Seed by chunk so shared layers see identical inputs.
    prompt_direction = (
        torch.randn(config.hidden_size, generator=torch.Generator().manual_seed(999)) if fill_synthetic_prefix else None
    )
    prefix_chunk = functools.partial(
        prefix_chunk_input,
        mesh_device,
        config,
        chunk=chunk,
        shard_dims=shard_dims,
        real_data=real_data,
        prompt_direction=prompt_direction,
    )
    fill = functools.partial(
        fill_prefix, rope=rope, cache=cache, chunk=chunk, chunk_input=prefix_chunk, force_kv_only=fill_synthetic_prefix
    )

    if fill_synthetic_prefix or real_data is not None:
        fill(mla, kvpe_cache, cache_layer_idx, index_kv_cache)
        x = prefix_chunk(cache)
    else:
        x = chunk_to_device(
            mesh_device, make_hidden(chunk, config.hidden_size, seed=42)[:, :chunk].unsqueeze(0), shard_dims
        )
    case = SparsePerfCase(mla, x, rope, kvpe_cache, index_kv_cache, cache_layer_idx, tuple(shard_dims))
    if not (shared_layer or fill_synthetic_prefix):
        return case

    indices = chunk_topk(
        mla, x, rope, kvpe_cache, start=cache, cache_layer_idx=cache_layer_idx, index_kv_cache=index_kv_cache
    )
    historical_rows = None
    if fill_synthetic_prefix:
        # Sample one chip outside timing. A tied, zero-filled prefix collapses the 160 top-k lists
        # to nearly one list of historical rows, even though every query returns 2048 valid keys.
        sample = ttnn.to_torch(ttnn.get_device_tensors(indices)[0]).long()
        historical_rows = sample[(sample >= 0) & (sample < cache)].unique().numel()
        print(f"{variant.name} cache={cache} chip 0 distinct historical KV rows={historical_rows}")
        assert historical_rows > 2 * sample.shape[-1], f"Top-k collapsed to {historical_rows} historical KV rows"
    if not shared_layer:
        case.distinct_historical_rows_chip0 = historical_rows
        ttnn.deallocate(indices)
        return case

    planner = mla.tt_ccl.sparse_kv_dispatch_planner  # None where the dispatch is unsupported: the shared layer gathers
    prefix_entry = planner.prefetched.get(mla_layer_idx + 1) if planner is not None else None
    # Free the full layer before building the shared one: ttMLA holds reference cycles, so without a collection its
    # buffers would linger and could be freed mid-measurement.
    ttnn.deallocate(index_kv_cache)
    ttnn.deallocate(kvpe_cache.storage)
    del case, mla, kvpe_cache, index_kv_cache
    gc.collect()
    # The shared layer after the full layer, in the same stage extended by one layer, so it has a shared successor.
    assert config.indexer_types[mla_layer_idx + 1 : mla_layer_idx + 3] == ["shared"] * 2
    shared = ttMLA(
        config,
        dict(random_mla_weights(config)),
        mesh_device,
        topology=topology,
        layer_idx=mla_layer_idx + 1,
        seq_len=total,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        is_chunked=True,
        active_seq_len=chunk,
        layer_num=mla_layer_num + 1,
        first_layer_idx=first_layer_idx,
        has_indexer=True,
        sparse_kv_cache_format=kv_cache_format,
    )
    shared_kvpe_cache = init_mla_kv_cache(
        cache_format=kv_cache_format,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=total,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=mla_layer_num + 1,
        tp_axis=kv_tp_axis,
    )
    if fill_synthetic_prefix:
        fill(shared, shared_kvpe_cache, cache_layer_idx + 1)
    return SparsePerfCase(
        shared,
        x,
        rope,
        shared_kvpe_cache,
        None,
        cache_layer_idx + 1,
        tuple(shard_dims),
        indexer_indices=indices,
        prefix_entry=prefix_entry,
        distinct_historical_rows_chip0=historical_rows,
    )


BOX = detect_box(detect_num_devices())


def gate_params():
    if BOX is None:
        return [
            pytest.param(
                (8, 4),
                {},
                "kimi_k3_1",
                "kimi_k3_1",
                marks=pytest.mark.skip(reason="sparse MLA perf gate runs on Blackhole Galaxy and LoudBox only"),
            )
        ]
    # The model's L1_SMALL: ops keep their carried semaphores there, else they pin general L1 below the layer's tensors.
    l1_small = {
        "kimi_k3_1": KimiK31Adapter.l1_small_size,
        "glm_5_3": GLM53Adapter.l1_small_size,
        "mistral_large_4": MistralLarge4Config.L1_SMALL_SIZE,
    }
    params = []
    for case, (variant, _) in GATE_CASES.items():
        ml4 = variant == "mistral_large_4"
        if ml4 and BOX.name not in ML4_GATE_BOXES:
            continue
        dp = BOX.device_params(
            fabric_payload_size=model_fabric_payload(variant),
            worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE,
            trace_region_size=16 * 1024 * 1024,
            l1_small_size=l1_small[variant],
        )
        params.append(pytest.param(BOX.mesh, dp, variant, case, id=f"{BOX.id}-{case}"))
    return params


def real_data_params():
    """Read captured rows at their original token positions, re-sharded to the box by build_sparse_perf_case."""
    if BOX and BOX.name == "Galaxy 4x4" and os.getenv("M5_CHECKPOINT") and os.getenv("M5_DSA_TRACE"):
        from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig

        name = "mistral_5_flash"
        params = BOX.device_params(
            fabric_payload_size=model_fabric_payload(name),
            l1_small_size=FlashConfig.L1_SMALL_SIZE,
            trace_region_size=32 << 20,
        )
        # One growing prefix per layer keeps all four probes in one checkpoint load.
        return [
            pytest.param(BOX.mesh, params, name, name, layer, tuple(REAL_DATA_CASES), id=f"{BOX.id}-{name}-{layer}")
            for layer in M5_REAL_DATA_LAYERS
        ]
    if BOX is None or BOX.name not in ("Galaxy", "Galaxy 4x4 subtorus", "LoudBox"):
        return [
            pytest.param(
                (8, 4),
                {},
                "glm_5_3",
                "glm_5_3",
                next(iter(REAL_DATA_LAYERS)),
                next(iter(REAL_DATA_CASES)),
                marks=pytest.mark.skip(
                    reason="real-data sparse MLA perf requires a Blackhole Galaxy 8x4, its 4x4 subtorus or a LoudBox 2x4"
                ),
            )
        ]
    # Keep absolute prompt positions. 128K is the long context supported by the LB gate.
    depths = ("64k", "128k") if BOX.name == "LoudBox" else REAL_DATA_CASES
    return [
        pytest.param(*p.values, layer, data, id=f"{p.id}-{layer}-{data}")
        for p in gate_params()
        for layer in REAL_DATA[GATE_CASES[p.values[3]][0]][1]
        for data in depths
    ]


# Retokenized GLM 5.3 prompt, including two chunks after the 512k benchmark prefix.
M5_CAPTURE_ROWS = 517120
M5_PROMPT_SHA256 = "a83ce75e69bf7614bd8f88bd9b81417b9013b094ae7ce426869172a7d50c8d41"


def check_tokens(tokens):
    if len(tokens) != M5_CAPTURE_ROWS or token_hash(tokens) != M5_PROMPT_SHA256:
        raise ValueError("Expected the first 517,120 Flash tokens of code_debug")


def input_dir(root, layer):
    return root / "decoder_io" / f"attention_input_layer_{layer}"


def selected_file(root, layer, start):
    return root / "selected" / f"{start}-L{layer}.safetensors"


class FlashInputs:
    """Implements the sparse MLA prefix_chunk_input real-data interface."""

    def __init__(self, root, layer):
        self.root, self.layer = Path(root), layer
        metadata = json.loads((self.root / "metadata.json").read_text())
        check_tokens(metadata["token_ids"])
        self.folder = input_dir(self.root, layer)

    def layer_input(self, config, start, end):
        x = read_sharded_rows(self.folder, self.folder.name, start, end)
        assert x.shape == (end - start, config.hidden_size) and torch.isfinite(x).all()
        return x[None, None].bfloat16()

    def selection(self, start):
        return load_file(selected_file(self.root, self.layer, start))["ids"]


def prefix_steps(att, cache, slot, starts, source=None):
    """Advance one cache with the shared MLA generator, independent of the transport under test."""
    config = SimpleNamespace(hidden_size=FlashConfig.EMB_SIZE)
    direction = None if source else torch.randn(config.hidden_size, generator=torch.Generator().manual_seed(999))
    for pos in range(0, starts[-1] + M5_CHUNK, M5_CHUNK):
        x = prefix_chunk_input(
            att.mesh, config, pos, chunk=M5_CHUNK, shard_dims=[-2, -1], real_data=source, prompt_direction=direction
        )
        if pos in starts:
            yield pos, x
        if pos != starts[-1]:
            # Rewrite measured rows too. The next probe must not depend on the last trace replay.
            att.indexer.write_k(
                x, M5_CHUNK // 4, pos, cache_user_id=slot, index_kbuf=cache.index, actual_end=pos + M5_CHUNK
            )
            ttnn.deallocate(att.write_kv(x, cache, slot, pos, pos + M5_CHUNK))
        ttnn.deallocate(x)


def flash_prefixes(mesh, request, i, starts, *, synthetic=False, crossover=False):
    """Advance one cache per layer and input source. Only prefix writes run between probes."""
    import pytest

    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import LAYERS_PER_STAGE, FlashStage
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power

    if not synthetic and not (root := os.environ.get("M5_DSA_TRACE")):
        pytest.fail("Set M5_DSA_TRACE to the 517,120-token Flash code_debug capture")
    require_high_power(f"mistral_5_flash sparse MLA Galaxy 4x4 L{i} starts={starts}")
    source = None if synthetic else FlashInputs(Path(root), i)
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[i])
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, i // LAYERS_PER_STAGE, forward_chunks=1, users=FlashConfig.MAX_USERS)
    layout = stage.layout
    slot = stage.token_slots() - 1
    att = stage.direct_mqa(mesh, ref.cfg, ref.w[i], i)
    request.addfinalizer(att.release_sparse_mla_overlap_manager)
    assert att._dispatch is not None and att.local == layout.dsa.index(i)
    cache = stage.allocate_caches(mesh, attention_only=True)
    if crossover:
        # Only the forced HBAG control needs the longer buffer. Reserve once before first use.
        att.tt_ccl.reserve_mla_sparse_kv_gather_rows(**att._sparse_kv_gather_spec, rows=starts[-1] + M5_CHUNK)
    request.addfinalizer(lambda: setattr(att._dispatch, "full_layers_dispatch", False))
    for pos, x in prefix_steps(att, cache, slot, starts, source):
        words = (slot, pos, pos + M5_CHUNK)
        metadata = tuple(_metadata_msg(mesh, (w,)) for w in words), _metadata_msg(mesh, words)
        step = partial(att, x, cache, slot=0, start=0, end=M5_CHUNK, device_chunk=metadata)
        yield att, source, cache, slot, x, step


def flash_real_cases(mesh, request, layer, depths):
    """Build one prefix, then check the saved IDs and host-addressed result before timing each probe."""
    starts = [REAL_DATA_CASES[d] for d in depths]
    probes = flash_prefixes(mesh, request, M5_REAL_DATA_LAYERS[layer], starts)
    for depth, start, (att, source, cache, slot, x, step) in zip(depths, starts, probes, strict=True):
        with selected_rows(att) as selected:
            ref = att(x, cache, slot=slot, start=start, end=start + M5_CHUNK)
        ids = global_ids(mesh, selected.pop())
        torch.testing.assert_close(ids, source.selection(start), rtol=0, atol=0)
        counts = dsa_row_counts(ids.numpy(), start)["historical"]
        att._dispatch.full_layers_dispatch = att._full_layer_dispatches(start, None)
        actual = step()
        for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(ref), strict=True):
            torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), atol=0, rtol=0)
        ttnn.deallocate(actual)
        ttnn.deallocate(ref)
        yield depth, SimpleNamespace(
            mla=att, forward=lambda _, run=step: run(), historical_rows=counts, distinct_historical_rows_chip0=counts[0]
        ), "pretrained"

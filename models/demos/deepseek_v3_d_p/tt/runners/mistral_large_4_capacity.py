# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DRAM a Mistral Large 4 prefill stage needs per bank, so a stage that cannot fit is refused at bind time.

A stage's chips hold, per DRAM bank (``StageDram``):

* ``weights``: the stage's layers as the TTNN weight cache stores them (bytes per chip of each layer kind, measured),
  the MoE block's head weights each MoE layer loads from the checkpoint at start-up (router and shared expert), and on
  the first stage the embedding. The last prefill stage builds no final norm or LM head (the model has no MTP).
* ``kv_per_user``: one user's KVPE slot on every layer (KV-sharing consumers included), the same in the KVPE cache's
  export copy (decode's bf16 rows, ``MlaKvCache.export``) when it has one, and indexer-key slot on every
  full-indexer layer, from the caches' row formats (``allocate_dsa_kv_caches``).
* ``runtime``: what a built and compiled runtime holds besides weights and caches (forward and CCL buffers; not broken
  down), which grows with the KV window.
* ``transient``: the largest free block a forward still needs on top of all of that.

Measured, by the Mistral Large 4 capacity probe (tt_metal_tracker-5nmd.2.19, I4: 4x4 tray half, SP 4 on axis 0, 1 user,
2026-12-08; logs in .orch/logs/ml4-reload/):

* Weight bytes by layer kind: the host count of the 4x4 cache's tensorbins (``capacity-host-20261208T023906Z.log``),
  which equals what those tensorbins occupy when loaded onto the mesh, to the page (``dev5-20261208T024809Z.log``,
  layers 0 and 1). That count had kv_a_proj_with_mqa at bfloat8_b; its bfloat16 increment is derived from the shard's
  tiles (``KV_A_PROJ_BF16_EXTRA_BYTES_PER_CHIP``).
* KV: the formula below gives the probe's KV allocation to within 4 KiB per bank, the same for 1 and 4 users
  (``capacity-rank{0,1}-1064960-{1,4}u.json``: 240,285,696 and 231,233,536 B per bank for one user on layers 0-35
  and 36-71).
* ``runtime``: two real MoE layers (1, 2) built from the cache on top of stand-ins for the rest of a resident 36-layer
  stage, compiled and trace-captured as the manifest runs them (traced), less what this module charges for those two
  layers' weights and KV (``capacity-moe-forward-traced-{8192,1064960}.json``: 19,578,048 B per bank at the 8,192
  window, chunk 2048; 146,526,208 at 1,064,960, chunk 2560). Traced holds more than eager at both windows (by 0.6 and
  3.3 MB). Linear in the window between the two points. Per layer beyond the probe's two: the eager 1-layer and
  2-layer probes at 1,064,960 (``capacity-moe-forward-eager-1064960-{1l,2l}.json``) differ by 559,168 B per bank.
* ``transient``: the eager forward run with the largest free block squeezed to 64 MiB per bank passed at the 1,064,960
  window and failed at 32 MiB (``dev11-moe-20261208T031305Z.log``); at 8,192 it passed with 1 MiB.

Assumed, not measured:

* The per-layer runtime increment (559,168 B per bank, eager, 1M window) holds at every window and in traced mode, and
  the rest of ``runtime`` does not depend on the stage's layer count; no stage of more than two real layers was built.
  The two windows' points were taken at different chunks (2048 and 2560), so the interpolation mixes them.
* ``runtime`` and ``transient`` do not depend on the user count (the 4-user probe allocated KV only, it ran no
  forward), and ``transient`` is charged at 64 MiB at every window.
* The MoE head (router bf16 replicated, shared expert bf8 TP-sharded) is the probe's estimate of what the MoE block
  prepares, not a measurement. Per real layer it is covered by measurement: a built runtime occupies less than the
  weight table and head charge before compiling (113,197,312 against 146,225,408 B per bank for layers 1-2) because the
  rest of its weights load at compile, and built + compiled less KV is 215,770,048 B per bank with one real layer and
  289,441,920 with two, so a real layer costs its charge plus the per-layer increment (73,671,872 = 73,112,704 +
  559,168). The charge is accurate, not conservative.
* The guard's user counts are predictions until a resident 36-layer (or 9-layer) stage is measured.

Applies to the 4x4 stage at chunks up to 2560 tokens (larger chunks grow the MoE buffers and were not measured).
"""

from __future__ import annotations

from dataclasses import dataclass

# The largest chunk the runtime buffers above were measured at (the 1M point; the 8K point used 2048).
MEASURED_CHUNK_SIZE = 2560

# Cached weight bytes per chip of each layer kind (4x4 stage, SP on axis 0), I4 host count, taken while the cache held
# kv_a_proj_with_mqa at bfloat8_b.
_I4_LAYER_WEIGHT_BYTES_PER_CHIP = {
    "dense": 163_963_904,  # layer 0: dense FFN, own indexer, own KV
    "moe": 553_247_744,  # e.g. layer 1: own indexer, own KV, RoPE
    "moe_nope": 562_783_232,  # e.g. layer 3: own indexer, own KV, NoPE (wider q)
    "moe_shared_indexer": 545_780_736,  # e.g. layer 17: reuses the previous full layer's top-k
    "moe_kv_consumer": 561_842_176,  # e.g. layer 39: attends to layer 35's KV (no KV branch), own indexer, NoPE
}
# kv_a_proj_with_mqa is cached at bfloat16 (MistralLarge4Config.KV_A_PROJ_BF16, tt_metal_tracker-5nmd.2.23): a chip's
# TP shard [hidden / 4, kv_lora_rank + qk_rope] = [1536, 576] is 864 tiles of 2048 B instead of 1088 B. Every layer kind
# that owns its KV carries one; the KV consumer has none.
KV_A_PROJ_BF16_EXTRA_BYTES_PER_CHIP = 864 * (2048 - 1088)  # 829,440
LAYER_WEIGHT_BYTES_PER_CHIP = {
    kind: measured + (0 if kind == "moe_kv_consumer" else KV_A_PROJ_BF16_EXTRA_BYTES_PER_CHIP)
    for kind, measured in _I4_LAYER_WEIGHT_BYTES_PER_CHIP.items()
}

# Runtime buffers per bank of the probe's two-layer stage at its two windows, traced: (built + compiled + captured) -
# (the two layers' weights and KV as charged here).
_RUNTIME_LAYERS = 2
_RUNTIME_BYTES_PER_BANK = ((8_192, 19_578_048), (1_064_960, 146_526_208))
# What one more layer adds (eager, 1M window: the 2-layer probe's residual less the 1-layer probe's).
_RUNTIME_BYTES_PER_BANK_PER_LAYER = 559_168
# The largest free block per bank a forward needed at the measured 1,064,960 window (passed at 64 MiB, not at 32).
TRANSIENT_BYTES_PER_BANK = 64 * 2**20

_DRAM_ALIGNMENT = 64  # Blackhole DRAM page alignment: a row-major KV row is padded to it (656 -> 704 B)
_TILE = 32
_TILE_BYTES = {"bfloat8_b": 1088}


@dataclass(frozen=True)
class DramBanks:
    """A stage mesh's DRAM, as each chip has it: ``count`` banks of ``bytes_per_bank``."""

    count: int
    bytes_per_bank: int

    @classmethod
    def of(cls, mesh_device) -> "DramBanks":
        import ttnn
        from models.demos.common.prefill.runners.migration import get_num_dram_banks

        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        return cls(get_num_dram_banks(mesh_device), view.total_bytes_per_bank)


@dataclass(frozen=True)
class StageDram:
    """Bytes per DRAM bank of one stage (see the module docstring)."""

    weights: int
    kv_per_user: int
    runtime: int
    transient: int

    def need(self, users: int) -> int:
        return self.weights + users * self.kv_per_user + self.runtime + self.transient

    def max_users(self, bytes_per_bank: int) -> int:
        return max(0, (bytes_per_bank - self.need(0)) // self.kv_per_user)


def layer_kind(config, layer: int) -> str:
    """The key of ``LAYER_WEIGHT_BYTES_PER_CHIP`` that sizes ``layer``'s weights."""
    if layer < config.first_k_dense_replace:
        return "dense"
    shared_indexer = config.indexer_types[layer] == "shared"
    owns_kv = config.kv_source_layers[layer] == layer
    nope = not config.no_rope_layers[layer]
    kind = {
        (False, True, False): "moe",
        (False, True, True): "moe_nope",
        (True, True, False): "moe_shared_indexer",
        (False, False, True): "moe_kv_consumer",
    }.get((shared_indexer, owns_kv, nope))
    if kind is None:
        raise ValueError(
            f"layer {layer} (shared indexer {shared_indexer}, owns KV {owns_kv}, NoPE {nope}) is of a kind whose "
            "weights were never measured"
        )
    return kind


def _moe_head_bytes_per_chip(config, tp: int) -> int:
    """The MoE block's router (hidden x experts, bf16, replicated) and shared expert (gate, up, down, bf8, TP-sharded),
    as the probe charged them."""
    router = config.hidden_size * config.n_routed_experts * 2
    shared_elements = 3 * config.hidden_size * config.moe_intermediate_size * config.n_shared_experts // tp
    return router + shared_elements // (_TILE * _TILE) * _TILE_BYTES["bfloat8_b"]


def _embedding_bytes_per_chip(config, tp: int) -> int:
    """bf16, the hidden dim sharded over TP."""
    return config.vocab_size * config.hidden_size * 2 // tp


def _row_bytes(width: int, dtype_name: str, tile: bool) -> int:
    """DRAM bytes one token's row of a cache occupies."""
    if tile:
        return -(-width // _TILE) * _TILE_BYTES[dtype_name] // _TILE
    elem = {"fp8_e4m3": 1, "bfloat16": 2}[dtype_name]
    return -(-width * elem // _DRAM_ALIGNMENT) * _DRAM_ALIGNMENT


def kvpe_row_bytes(config, cache_format) -> int:
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, MlaKvCacheGeometry

    width = cache_format.storage_width(MlaKvCacheGeometry.from_config(config))
    dtype = {
        MlaKvCacheFormat.SCALED_FP8: "fp8_e4m3",
        MlaKvCacheFormat.BF16_RM: "bfloat16",
        MlaKvCacheFormat.BFP8_TILE: "bfloat8_b",
    }[cache_format]
    return _row_bytes(width, dtype, tile=cache_format == MlaKvCacheFormat.BFP8_TILE)


def _runtime_bytes_per_bank(max_seq_len: int, num_layers: int) -> int:
    (w0, r0), (w1, r1) = _RUNTIME_BYTES_PER_BANK
    per_window = r0 + (r1 - r0) * (max_seq_len - w0) // (w1 - w0)
    return per_window + (num_layers - _RUNTIME_LAYERS) * _RUNTIME_BYTES_PER_BANK_PER_LAYER


def stage_dram(config, params, cache_format, num_banks: int, export_format=None) -> StageDram:
    """What the stage ``params`` (its layers, window and mesh) needs per DRAM bank, a chip's bytes spread evenly over
    its ``num_banks`` banks; ``cache_format`` is the KVPE cache's, ``export_format`` its export copy's (decode's row
    format, one slot per layer as the cache), if it has one. See the module docstring for each part."""
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank

    if params.chunk_size > MEASURED_CHUNK_SIZE:
        raise ValueError(
            f"chunk_size {params.chunk_size}: the stage's DRAM is measured at chunks up to {MEASURED_CHUNK_SIZE} "
            "tokens; a larger chunk's MoE buffers are not"
        )
    tp = params.tp_factor
    layers = range(params.first_layer_idx, params.first_layer_idx + params.num_layers)
    weights = sum(LAYER_WEIGHT_BYTES_PER_CHIP[layer_kind(config, layer)] for layer in layers)
    weights += sum(_moe_head_bytes_per_chip(config, tp) for layer in layers if layer >= config.first_k_dense_replace)
    if params.is_first_rank:
        weights += _embedding_bytes_per_chip(config, tp)

    tokens_per_chip = params.max_seq_len // (params.sp_factor * tp)
    full_layers = full_indexer_rank(config, layers.stop) - full_indexer_rank(config, layers.start)
    kv_row = params.num_layers * kvpe_row_bytes(config, cache_format)
    if export_format is not None:
        kv_row += params.num_layers * kvpe_row_bytes(config, export_format)
    index_row = full_layers * _row_bytes(config.index_head_dim, "bfloat8_b", tile=True)
    return StageDram(
        weights=-(-weights // num_banks),
        kv_per_user=tokens_per_chip * (kv_row + index_row) // num_banks,
        runtime=_runtime_bytes_per_bank(params.max_seq_len, params.num_layers),
        transient=TRANSIENT_BYTES_PER_BANK,
    )

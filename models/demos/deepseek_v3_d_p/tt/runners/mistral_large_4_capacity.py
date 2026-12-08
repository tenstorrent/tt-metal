# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DRAM a Mistral Large 4 prefill stage needs per bank, so a stage that cannot fit is refused at bind time.

A stage's chips hold, per DRAM bank (``StageDram``):

* ``weights``: the stage's layers as the TTNN weight cache stores them (bytes per chip of each layer kind, measured),
  the MoE block's head weights each MoE layer loads from the checkpoint at start-up (router and shared expert), and on
  the first stage the embedding. The last prefill stage builds no final norm or LM head (the model has no MTP).
* ``kv_per_user``: one user's KVPE slot on every layer (KV-sharing consumers included) and indexer-key slot on every
  full-indexer layer, from the caches' row formats (``allocate_dsa_kv_caches``).
* ``runtime``: what a built and compiled runtime holds besides weights and caches (forward and CCL buffers; not broken
  down), which grows with the KV window.
* ``transient``: the largest free block a forward still needs on top of all of that.

Every number is the Mistral Large 4 capacity probe's (tt_metal_tracker-5nmd.2.19, I4: 4x4 tray half, SP 4 on axis 0,
2560-token chunks, 1 user, 2026-12-08; logs in .orch/logs/ml4-reload/):

* Weight bytes by layer kind: the host count of the 4x4 cache's tensorbins (``capacity-host-20261208T023906Z.log``),
  which equals what the loaded tensors occupy on device to the page (``dev5-20261208T024809Z.log``, layers 0 and 1).
* The KV formula below gives the probe's KV allocation to within 4 KiB per bank, the same for 1 and 4 users
  (``capacity-rank{0,1}-1064960-{1,4}u.json``: 240,285,696 and 231,233,536 B per bank for one user on layers 0-35
  and 36-71).
* ``runtime``: a runtime of two real MoE layers (1, 2) on top of the rest of a resident 36-layer stage, built, compiled
  and run on the last chunk of the window, less those two layers' weights and KV (``capacity-moe-forward-eager-
  {8192,1064960}.json``), linear in the window between the two measured windows.
* ``transient``: the same forward run with the largest free block squeezed to 64 MiB per bank passed at the 1,064,960
  window and failed at 32 MiB (``dev11-moe-20261208T031305Z.log``); at 8,192 it passed with 1 MiB. 64 MiB is charged
  at every window.

Applies to the 4x4 stage at chunks up to 2560 tokens (larger chunks grow the MoE buffers and were not measured).
"""

from __future__ import annotations

from dataclasses import dataclass

# The probe's chunk; the runtime buffers above were measured at it.
MEASURED_CHUNK_SIZE = 2560

# Cached weight bytes per chip of each layer kind (4x4 stage, SP on axis 0), I4 host count.
LAYER_WEIGHT_BYTES_PER_CHIP = {
    "dense": 163_963_904,  # layer 0: dense FFN, own indexer, own KV
    "moe": 553_247_744,  # e.g. layer 1: own indexer, own KV, RoPE
    "moe_nope": 562_783_232,  # e.g. layer 3: own indexer, own KV, NoPE (wider q)
    "moe_shared_indexer": 545_780_736,  # e.g. layer 17: reuses the previous full layer's top-k
    "moe_kv_consumer": 561_842_176,  # e.g. layer 39: attends to layer 35's KV (no KV branch), own indexer, NoPE
}

# Runtime buffers per bank at the two measured windows: (built + compiled) - (the two layers' weights and KV).
_RUNTIME_BYTES_PER_BANK = ((8_192, 18_951_232), (1_064_960, 143_212_416))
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


def _runtime_bytes_per_bank(max_seq_len: int) -> int:
    (w0, r0), (w1, r1) = _RUNTIME_BYTES_PER_BANK
    return r0 + (r1 - r0) * (max_seq_len - w0) // (w1 - w0)


def stage_dram(config, params, cache_format, num_banks: int) -> StageDram:
    """What the stage ``params`` (its layers, window and mesh) needs per DRAM bank, a chip's bytes spread evenly over
    its ``num_banks`` banks; ``cache_format`` is the KVPE cache's. See the module docstring for each part."""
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
    index_row = full_layers * _row_bytes(config.index_head_dim, "bfloat8_b", tile=True)
    return StageDram(
        weights=-(-weights // num_banks),
        kv_per_user=tokens_per_chip * (kv_row + index_row) // num_banks,
        runtime=_runtime_bytes_per_bank(params.max_seq_len),
        transient=TRANSIENT_BYTES_PER_BANK,
    )

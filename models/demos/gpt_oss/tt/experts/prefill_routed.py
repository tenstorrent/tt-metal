# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Routed (top-k only) prefill MoE experts for a single-row mesh (Blackhole 1xN).

The dense prefill path (experts/prefill.py) runs every token through all experts at TP width. This path computes
only the routed (token, expert) pairs, with local expert parallelism on the TP axis:

  * each of the N devices holds num_experts / N whole experts (hidden x intermediate at full width); on 1x4 the
    expert -> device assignment is a per-layer calibrated permutation that balances the devices' token-pair load
    (prefill_routed_placement.py, GPT_OSS_ROUTED_PREFILL_PLACEMENT): the weights are placed in that order and the
    MLP's routed router emits slot ids (TopKRouter.with_expert_order), so every table below stays the identity;
  * the replicated input x and the router's top-k ids stay on every device; each device keeps only the pairs whose
    expert it holds and packs their tokens into tile-aligned per-expert regions (chip-local, no fabric traffic);
  * unified_routed_expert_moe runs the local experts on their regions (SwiGluOai with biases);
  * a gather back to [token, slot] and post_combine_reduce apply the router weights and sum the top-k slots, giving
    this device's partial MoE output (zero for tokens routed elsewhere);
  * one all-reduce over the mesh row sums the partials, the same collective the dense TP path ends with.

Counts and region offsets come from masked_bincount (masked to this device's experts by the dispatch table) and
offset_cumsum along cluster_axis 1 (the row; TtMoERoutingSetup's axis 0 has one device here), where the other
devices contribute zero to this device's experts. The token packing and the gather back use stock ops (fp32 one-hot
ranks, scatter, embedding) instead of deepseek_prefill.dispatch / combine: those accept only cluster_axis 0 and need
a neighbour along it, which a 1xN mesh does not have.

Numerics policy: LoFi, bf16 dest accumulation, bf8 activations, bf4 weights except the layers in
ROUTED_PREFILL_BF8_LAYERS (layers 0 and 1), which hold bf8 weights. unified_routed_expert_moe hardcodes
LoFi and bf16 dest (FP32_DEST_ACC_EN = False in routed_ffn/plan.py, the port of the ttnn op's
unified_routed_expert_ffn_program_factory.cpp kFp32DestAccEn) and rejects any other compute_kernel_config, so this
module does not pass one.

Only one sequence per call (batch 1, leading dims all 1); anything else runs the dense prefill path.

TP mode (the batch-1 fused decode model, MLP.indexed_decode with the GPTQ split decode streams): the routed experts
hold no weights of their own. Every device runs all experts on its TP quarter of the intermediate dimension (768
padded columns at TP 4), reading the rounded (GPTQ, tile-transposed bfloat4_b) part of the decode experts' gate|up
and down streams through a host-built page table (stream_pages.py; unified_routed_expert_moe weight_pages, run by the
model's own generic_op port of the op, routed_ffn/op.py, whose kernels live in routed_ffn/kernels). Every
device computes every (token, expert) pair; its outputs are partial sums over its intermediate quarter, and the same
closing reduction (all-reduce / reduce-scatter / per-user reduce) sums them. The down bias is non-zero on device 0
only, so the sum adds it once. Placement (prefill_routed_placement.py) does not apply. The bf16 biases are the values
decode adds (unpacked from the streams' bias tiles) and cached under their own names.

Dense TP mode (the batch-32 model, MLP.dense_decode): the same TP dispatch, reading the batched dense decode MoE
weights (experts/weights.py load_dense_decode_expert_weights: gate / up [H, E * 736], down [E * 736, H], DRAM
width-sharded, normal tiles of the decode weight dtype, each expert's 720 columns zero padded to 23 whole tiles)
through a page table (stream_pages.py dense_page_table), so prefill computes with the values batch-32 decode reads.
The biases are copies, made on device, of the dense decode biases (the down bias non-zero on device 0 only).
"""

import hashlib
import math
import os
import types
import weakref
from pathlib import Path

import torch
import ttnn
from loguru import logger
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping, get_ep_mesh_mapper
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import TtRoutedExpert, routed_expert_weight_memory_config

from models.demos.gpt_oss.config import Mode
from models.demos.gpt_oss.settings import flag, setting
from models.demos.gpt_oss.tt.topo import ring_topology as _ring_topology

from ..batched_prefill import batched_reduce_links, per_user_reduce, ring_reduce_scatter
from .combine import post_combine_reduce as combine_reduce
from .prefill_routed_placement import ROUTED_EXPERT_PLACEMENT, ROUTED_EXPERT_PLACEMENT_DEVICES
from .routed_ffn import unified_routed_expert_moe as routed_ffn_moe
from .tp_route import TpRoute

ROUTED_PREFILL_ENV = "GPT_OSS_ROUTED_PREFILL"
ROUTED_PREFILL_MIN_SEQ_ENV = "GPT_OSS_ROUTED_PREFILL_MIN_SEQ"
ROUTED_PREFILL_CHUNK_ENV = "GPT_OSS_ROUTED_PREFILL_CHUNK"
# Expert -> device placement of the routed experts: "calibrated" (default) holds each layer's experts in the order of
# ROUTED_EXPERT_PLACEMENT (prefill_routed_placement.py), "identity" keeps expert e on device e // (E / N).
ROUTED_PREFILL_PLACEMENT_ENV = "GPT_OSS_ROUTED_PREFILL_PLACEMENT"
ROUTED_PREFILL_PLACEMENT_DEFAULT = "calibrated"
# The routed path is the default where the mesh supports it (Blackhole, one mesh row: routed_prefill_mesh_supported);
# GPT_OSS_ROUTED_PREFILL=0 selects the dense all-expert prefill path instead.
ROUTED_PREFILL_DEFAULT = "1"
# Experts of the model the routed path is built and calibrated for (gpt-oss-20b: placements, bf8 layers, L1 budgets);
# gpt-oss-120b (128 experts) keeps the dense prefill path.
ROUTED_PREFILL_NUM_EXPERTS = 32
# Shortest prefill (tokens) that takes the routed path; shorter ones run dense.
ROUTED_PREFILL_MIN_SEQ_DEFAULT = 128
# Tokens per routed chunk: bounds the dispatch / expert-output buffers ([4C, H] bf16 per device). 16384 vs 8192
# measured 16K 583.2 -> 565.2 ms, 32K 1288.2 -> 1277.4, 64K 3027.4 -> 3004.9, 128K 8085.9 -> 8047.6 (fewer per-chunk
# fixed costs); DRAM at 128K: min free 19.4 -> 19.2 GiB per device (L10 lever c). 32768 vs 16384 (one-copy tree, BH 1x4,
# TP experts): b1 32K 747.1 -> 714.0 ms, 64K 1870.6 -> 1852.4, 128K 5397.7 -> 5364.6; b32 1K 603.8 -> 591.6,
# 8K 4922 -> 4834.5 (14.6 GB DRAM still free per device with the 32 x 64K KV cache).
# 32768 only in tensor-parallel mode (gpt-oss-20b on a Blackhole 1x4 mesh, where it was measured); the expert-parallel
# mode (other meshes) keeps 16384.
ROUTED_PREFILL_CHUNK_DEFAULT = 16384
ROUTED_PREFILL_CHUNK_TP_DEFAULT = 32768
# Chunks of at most this many tokens take their [C, C] prefix-sum operator from a shared [8192, 8192] constant, longer
# ones from the [chunk, chunk] one, so an 8K prompt reads the 8192 operator in place instead of a per-layer slice copy
# of the larger one (measured +6 ms TTFT at 8K with only the 16384 operator).
ROUTED_PREFIX_TRI_SMALL = 8192
# Chunks of a multiple of this many tokens (at least two blocks) take the blocked prefix sum (_SharedBlockedPrefix)
# instead of the [C, C] operator, whose read grows as C^2 (0.81 ms per 16384-token chunk on BH, a 64K-token batched
# forward has 4 per layer).
ROUTED_PREFIX_BLOCK = 512
# masked_bincount splits the token rows over a fixed 64-core grid.
ROUTED_PREFILL_SEQ_MULTIPLE = 64
# ttnn.scatter parallelizes over rows only, so the [1, k*C] row -> token scatter of _chunk runs on one core (1.5 ms per
# layer at C = 8192). From this chunk length up, the k*C pairs are split into ROUTED_SCATTER_GROUPS rows that scatter
# on separate cores into their own copy of the buffer, then a max over the copies merges them.
ROUTED_SCATTER_SPLIT_MIN_C = 1024
ROUTED_SCATTER_GROUPS = 32
# The combine reduces token blocks of at most this many tokens, so that the reduced [Cs, H] bf16 block (17 MiB at 3072)
# lives in L1 and only its bf8 cast goes to DRAM. (Sized when the combine still gathered a [Cs, k, H] copy into L1:
# 3072 vs 2048 measured b32 TTFT 512 -1.2%, 1K -0.5%, 2K -0.7%. One block per 16K chunk instead: 32K +0.8%, the
# reduced block no longer fits L1.)
ROUTED_COMBINE_BLOCK = 3072
# Combine block of the batched tensor-parallel prefill (whole users): its bf16 output stays in L1 for the per-user
# reduce. 48 MiB: an 8K prefill's 8192 x 2880 bf16 block (45 MiB) fits with the following programs' circular buffers.
TP_COMBINE_L1_BYTES = 48 << 20
# Largest chunk-size-dependent transient this module places in L1 (per device, interleaved). Above it the tensor goes
# to DRAM, so a larger GPT_OSS_ROUTED_PREFILL_CHUNK still runs instead of overflowing L1; the reduced combine block is
# bounded by ROUTED_COMBINE_BLOCK (3072 tokens: 17 MiB), which is under it.
ROUTED_L1_CAP_BYTES = 72 << 20
# Version of the cached routed-expert weights; the weight-cache completion marker records it (model_config.py). The
# GPTQ layers' files have their own names ("_tt" + source hash) and marker entry (":gptq<ROUTED_GPTQ_CACHE_VERSION>"),
# so a GPTQ-only change bumps that instead (a bump here makes every Blackhole 1xN mesh's gpt-oss-20b cache rebuild).
ROUTED_PREFILL_WEIGHTS_VERSION = 1
# Version of the GPTQ routed caches (GPT_OSS_PREFILL_GPTQ). 2: the fused decode model's routed experts read the decode
# streams (TP mode) and cache only their biases.
ROUTED_GPTQ_CACHE_VERSION = 2
# Name version of the EP mode's cache files (unchanged by the TP mode).
ROUTED_EP_FILES_VERSION = 1
ROUTED_CACHE_SUBDIR = "experts_routed_ep"
# TP mode: the bias cache files (the weights are the decode streams).
ROUTED_TP_FILES_VERSION = 1
ROUTED_TP_CACHE_SUBDIR = "experts_routed_tp"
# GPT_OSS_PREFILL_GPTQ=1: the bfloat4_b routed prefill experts read the same GPTQ weights as the decode experts
# (GPT_OSS_DECODE_SPLIT_ROUND_DIR: layer_<L>.pt rounded on the bfloat4_b grid whose 16-value exponent groups run along
# the INPUT dimension, inside one MXFP4 block). The weights use transposed tiles (ttnn.Tile transpose_tile), so their
# bfloat4_b groups run along the input dimension and hold those values exactly; the expert op transposes the tiles back
# as it unpacks them. The tile grid, sharding and reads are unchanged. Prefills the routed path does
# not take on its own (shorter than its minimum, or not a multiple of 64) are padded into it (MLP.__call__), so every
# batch-1 prefill reads these weights. The bfloat8_b layers keep the checkpoint values.
PREFILL_GPTQ_ENV = "GPT_OSS_PREFILL_GPTQ"
ROUTED_WEIGHTS_DTYPE = ttnn.bfloat4_b
# Layers whose routed expert weights are bfloat8_b instead of bfloat4_b ("all", "" or a comma list of layer ids).
# bf8 holds the MXFP4 checkpoint values almost exactly (weight rel. error ~1e-4 for gate/up); bf4 shares one exponent
# per 16 values and loses 12-16% of the weight norm on every layer. Layers 0 and 1 are the smallest set that passes the
# per-prompt accuracy guard (layer 0 alone does not); each bf8 layer costs ~0.2 ms TTFT at 1K, and "all" ~4 ms.
# Still true with GPT_OSS_PREFILL_GPTQ: layers 0 and 1 on the GPTQ bf4 values instead measured v4 KL 0.1066 vs 0.1001
# (9,216 positions, QuietBox 2), so prefill keeps the bf8 checkpoint values there while decode reads the GPTQ rounding.
ROUTED_PREFILL_BF8_LAYERS = "0,1"


def routed_prefill_enabled():
    return os.getenv(ROUTED_PREFILL_ENV, ROUTED_PREFILL_DEFAULT) == "1"


def routed_prefill_min_seq():
    return int(os.getenv(ROUTED_PREFILL_MIN_SEQ_ENV, str(ROUTED_PREFILL_MIN_SEQ_DEFAULT)))


def routed_prefill_chunk(tp_mode=False):
    default = ROUTED_PREFILL_CHUNK_TP_DEFAULT if tp_mode else ROUTED_PREFILL_CHUNK_DEFAULT
    chunk = int(os.getenv(ROUTED_PREFILL_CHUNK_ENV, str(default)))
    assert chunk > 0 and chunk % ROUTED_PREFILL_SEQ_MULTIPLE == 0, f"{ROUTED_PREFILL_CHUNK_ENV}={chunk}"
    return chunk


def routed_prefill_bf8_layers():
    """The bf8 layer spec ("all" or comma-separated layer indices; recorded in the weight-cache marker)."""
    return ROUTED_PREFILL_BF8_LAYERS


def prefill_gptq_enabled():
    return flag(PREFILL_GPTQ_ENV)


def _weights_tile(transposed):
    """The expert weights' ttnn.Tile: 32x32, transposed within itself when `transposed` (the GPTQ experts), else None
    (the default tile). unified_routed_expert_moe reads it from weight tensors, and takes it as weights_tile for
    table-addressed weights (byte streams, no tile of their own)."""
    return ttnn.Tile((ttnn.TILE_SIZE, ttnn.TILE_SIZE), transpose_tile=True) if transposed else None


def routed_weights_dtype(layer_idx):
    """Routed expert weight dtype of one layer: bfloat8_b for the layers in the bf8 list, else bfloat4_b."""
    spec = routed_prefill_bf8_layers()
    if spec == "all":
        return ttnn.bfloat8_b
    layers = {int(v) for v in spec.split(",") if v.strip() != ""}
    return ttnn.bfloat8_b if layer_idx is not None and int(layer_idx) in layers else ROUTED_WEIGHTS_DTYPE


def decode_stream_kinds(layer_idx):
    """(gate|up kind, down kind) of a layer's decode expert streams when both hold a rounded part the routed prefill
    can read (stream_pages.STREAM_*), else None. Mirrors experts/weights.py: split streams (GPT_OSS_DECODE_EXPERTS_SPLIT)
    with GPT_OSS_DECODE_SPLIT_RANKS set carry the rounded part, round-only for split_r0 with
    GPT_OSS_DECODE_SPLIT_ROUND_ONLY, else full [BFP4][BFP2][rounded BFP4] segments."""
    from ..fused_decode.config import (
        decode_experts_split,
        decode_split_dtype,
        decode_split_ranks_list,
        decode_split_round_only,
    )
    from .stream_pages import STREAM_FULL, STREAM_ROUND_ONLY

    if layer_idx is None or decode_split_ranks_list() is None:
        return None
    if decode_experts_split(str(int(layer_idx))) != frozenset(("gate_up", "down")):
        return None
    kinds = []
    for stream in ("gate_up", "down"):
        dtype = decode_split_dtype(int(layer_idx), stream)
        kinds.append(STREAM_ROUND_ONLY if decode_split_round_only() and dtype == "split_r0" else STREAM_FULL)
    return tuple(kinds)


def routed_tp_stream_supported(layer_idx, decode_weights):
    """Whether a layer's routed prefill experts read the decode streams (TP mode): the fused decode's expert streams
    exist (decode_weights), the prefill reads the GPTQ experts (GPT_OSS_PREFILL_GPTQ, the decode streams' rounded
    part), and both streams carry a rounded part (decode_stream_kinds). Every such layer reads it, the layers of
    ROUTED_PREFILL_BF8_LAYERS too: their bf8 copy would be a second copy of the experts (with the bf16
    closing sum the GPTQ values measured better than it, v4 KL 0.0748 vs 0.1001)."""
    return (
        decode_weights is not None
        and prefill_gptq_enabled()
        and layer_idx is not None
        and decode_stream_kinds(layer_idx) is not None
    )


def routed_tp_dense_supported(dense_weights):
    """Whether the routed prefill experts read the batched dense decode MoE weights (dense TP mode): they exist
    (experts/weights.py DenseDecodeExpertWeights), the prefill reads the GPTQ experts (GPT_OSS_PREFILL_GPTQ: the dense
    decode weights then hold the GPTQ rounding, weights.py dense_gptq_dir), every expert is whole tiles, and the weight
    dtype is one the page-table weights take (bfloat4_b / bfloat8_b). Without GPTQ the dense decode weights are the
    device's bf4 rounding of the checkpoint on every layer, layers 0 and 1 included (ROUTED_PREFILL_BF8_LAYERS keeps
    those on bf8), so prefill keeps its own experts (EP mode)."""
    return (
        dense_weights is not None
        and prefill_gptq_enabled()
        and dense_weights.intermediate_padded % ttnn.TILE_SIZE == 0
        and dense_weights.gate.dtype in (ttnn.bfloat4_b, ttnn.bfloat8_b)
    )


def routed_expert_order(layer_idx, num_experts, num_devices):
    """Expert order of one layer's routed experts, or None for the identity order.

    order[v] is the expert held at virtual slot v: device v // (E / N), local slot v % (E / N). The calibrated orders
    (prefill_routed_placement.py) balance the per-device token-pair load of a 1xN mesh with
    N = ROUTED_EXPERT_PLACEMENT_DEVICES; any other N, an uncalibrated layer and GPT_OSS_ROUTED_PREFILL_PLACEMENT=identity
    keep the identity order."""
    mode = os.getenv(ROUTED_PREFILL_PLACEMENT_ENV, ROUTED_PREFILL_PLACEMENT_DEFAULT).strip().lower()
    assert mode in ("calibrated", "identity"), f"{ROUTED_PREFILL_PLACEMENT_ENV}={mode!r}"
    if mode == "identity" or layer_idx is None or num_devices != ROUTED_EXPERT_PLACEMENT_DEVICES:
        return None
    order = ROUTED_EXPERT_PLACEMENT.get(int(layer_idx))
    if order is None or list(order) == list(range(num_experts)):
        return None
    assert sorted(order) == list(range(num_experts)), f"layer {layer_idx}: placement is not a permutation"
    return list(order)


def _l1_if_fits(nbytes, held=0):
    """L1 for a transient of nbytes per device when it fits under ROUTED_L1_CAP_BYTES (less `held` bytes of L1 a caller
    keeps resident), else DRAM."""
    return ttnn.L1_MEMORY_CONFIG if nbytes <= ROUTED_L1_CAP_BYTES - held else ttnn.DRAM_MEMORY_CONFIG


def pcr_out():
    """DFLASH_PCR_OUT=1 (default off): the combine writes each block straight into its narrow row view of the
    preallocated bf16 output (combine op output_tensor), instead of its own output plus a bf16 -> bf16 typecast copy.
    Bit-exact. "file:PATH" turns it on while PATH exists (in-boot A/B)."""
    v = os.environ.get("DFLASH_PCR_OUT", "0")
    if v.startswith("file:"):
        return os.path.exists(v[5:])
    return v == "1"


def fuse_rs_min():
    """URX_FUSE_RS_MIN (tokens, default 0 = off): from this batch-1 sequence length on, a sequence-parallel (scatter)
    prefill whose combine is one block runs the combine fused with the ring reduce-scatter of its output in one
    program (ttnn.experimental.deepseek_prefill.post_combine_reduce with URX_FUSE_RS=1: the combine produces the row
    slices in the order the ring reads them and signals each finished slice). Bit-exact vs combine +
    ring_reduce_scatter."""
    return int(os.environ.get("URX_FUSE_RS_MIN", "0") or "0")


def _narrowable(t, dim, start):
    """True when ttnn.narrow can view t from row start along dim (zero-copy): t is DRAM-interleaved, dim is its first
    dimension larger than 1, and the range starts on DRAM bank 0 (start page a multiple of the bank count)."""
    shape = list(t.padded_shape)
    dim = dim % len(shape)
    mem = t.memory_config()
    if mem.buffer_type != ttnn.BufferType.DRAM or mem.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    if any(shape[i] != 1 for i in range(dim)):
        return False
    inner = math.prod(shape[dim + 1 :])  # elements per row along dim (tile-padded for TILE)
    if t.layout == ttnn.TILE_LAYOUT:
        if start % ttnn.TILE_SIZE:
            return False
        pages = start * inner // (ttnn.TILE_SIZE * ttnn.TILE_SIZE)
    else:
        pages = start * inner // shape[-1]
    return pages % t.device().dram_grid_size().x == 0


def _row_view(t, dim, start, length):
    """Rows [start, start + length) of t along dim: a zero-copy ttnn.narrow view where _narrowable, else a ttnn.slice
    copy. Returns (tensor, owned): owned is True for a copy the caller deallocates; a view is only dropped."""
    if _narrowable(t, dim, start):
        return ttnn.narrow(t, dim, start, length), False
    rank = len(t.shape)
    dim = dim % rank
    begins = [0] * rank
    ends = list(t.shape)
    begins[dim] = start
    ends[dim] = start + length
    return ttnn.slice(t, begins, ends), True


def routed_prefill_mesh_supported(mesh_device, num_experts=32):
    """Single-row Blackhole mesh with more than one device whose column count divides the experts."""
    rows, cols = mesh_device.shape
    return rows == 1 and cols > 1 and num_experts % cols == 0 and ttnn.device.is_blackhole(mesh_device)


def routed_prefill_supported(mesh_device, mesh_config, hf_config, use_throughput_experts):
    """Whether the MLP builds the routed prefill experts (env flag, mesh, prefill parallelism)."""
    if not routed_prefill_enabled() or use_throughput_experts:
        return False
    if hf_config.num_local_experts != ROUTED_PREFILL_NUM_EXPERTS:
        return False
    if not routed_prefill_mesh_supported(mesh_device, hf_config.num_local_experts):
        return False
    prefill = mesh_config.get_config(Mode.PREFILL)
    return prefill.tp == mesh_device.shape[1] and prefill.sp == 1 and prefill.ep == 1 and mesh_config.tp_axis == 1


def _om(dev, name, _s=[None]):
    """(diagnosis, DFLASH_PF_OPTIME) synced device time of the routed MoE parts, into attention.prefill.OPT_ACC"""
    from ..attention import prefill as _apf_

    if not (_apf_.OPTIME and (_apf_.CHUNK is not None or _apf_.FRESH_ON)):
        return
    import time as _tm_

    ttnn.synchronize_device(dev)
    t = _tm_.perf_counter()
    if name is not None and _s[0] is not None:
        _apf_.OPT_ACC["moe_" + name] = _apf_.OPT_ACC.get("moe_" + name, 0.0) + (t - _s[0]) * 1e3
    _s[0] = t


class _SharedPrefixTri:
    """Strictly lower-triangular ones [Cmax, Cmax] bfloat4_b (row t has ones at columns < t), the exclusive
    prefix-sum operator of _pair_positions. One per (mesh device, Cmax), shared by every layer; a chunk of C < Cmax
    tokens uses its top-left [C, C] block, which is the same operator for C tokens. Built on first use."""

    def __init__(self, mesh_device, cmax):
        self.mesh_device = mesh_device
        self.cmax = cmax
        self.tensor = None

    def get(self):
        if self.tensor is None:
            ones = ttnn.ones(
                (self.cmax, self.cmax),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            tri = ttnn.tril(ones, diagonal=-1)
            ttnn.deallocate(ones)
            # 0/1 are exact in bfloat4_b (sign, shared exponent, 3-bit mantissa). The prefix matmul is bound by reading
            # this operand, so bf4 instead of bf8 halves its bytes (measured 0.375 -> 0.234 ms at C = 8192, one device).
            self.tensor = ttnn.typecast(tri, ttnn.bfloat4_b)
            ttnn.deallocate(tri)
        return self.tensor


# (mesh device id, Cmax) -> _SharedPrefixTri. Weak values: the layers hold the strong references, so the constant
# (36 MiB per device at Cmax = 8192) lives as long as the model that uses it.
_PREFIX_TRI_CACHE = weakref.WeakValueDictionary()


def _shared_prefix_tri(mesh_device, cmax):
    key = (mesh_device.id(), cmax)
    holder = _PREFIX_TRI_CACHE.get(key)
    if holder is None or holder.mesh_device is not mesh_device:
        holder = _SharedPrefixTri(mesh_device, cmax)
        _PREFIX_TRI_CACHE[key] = holder
    return holder


class _SharedBlockedPrefix:
    """Operators of the blocked exclusive prefix sum over C = nb * b tokens (b = ROUTED_PREFIX_BLOCK), bfloat4_b
    (0/1 values, exact): tri [nb, b, b], the strictly lower-triangular ones per block (prefix inside a block); ones
    [nb, 1, b] (block totals); tri_blocks [nb, nb], strictly lower-triangular (sum of the earlier blocks' totals).
    Their reads grow as C * b instead of C^2. One per (mesh device, C), shared by every layer; built on first use."""

    def __init__(self, mesh_device, C, block):
        assert C % block == 0, (C, block)
        self.mesh_device = mesh_device
        self.C = C
        self.block = block
        self.tensors = None

    def get(self):
        if self.tensors is None:
            nb, b = self.C // self.block, self.block
            kw = dict(
                device=self.mesh_device,
                dtype=ttnn.bfloat4_b,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            self.tensors = (
                ttnn.from_torch(torch.tril(torch.ones(b, b), diagonal=-1).expand(nb, b, b).contiguous(), **kw),
                ttnn.from_torch(torch.ones(nb, 1, b), **kw),
                ttnn.from_torch(torch.tril(torch.ones(nb, nb), diagonal=-1), **kw),
            )
        return self.tensors


_BLOCKED_PREFIX_CACHE = weakref.WeakValueDictionary()

# Program configs of the two batched matmuls of the blocked prefix (within: tri [nb, b, b] @ [nb, b, E]; totals:
# ones [nb, 1, b] @ [nb, b, E]). The ttnn default runs within on 16 cores and totals on 1. Measured on BH at
# nb = 32, b = 512, E = 32, ms per call: within 0.247 -> 0.033 (8x8, per_core_M 8),
# totals 0.158 -> 0.018 (8x4); exact (integer sums) over fresh inputs at C = 1024 .. 16384.
# A config that puts more than one output block on a core returned wrong sums (within, per_core_M 4 on 8x8 at
# nb >= 24), so each is used only where the blocks fit one per core.
_PREFIX_WITHIN_GRID, _PREFIX_WITHIN_PCM = (8, 8), 8
_PREFIX_TOTALS_GRID = (8, 4)


def _prefix_bmm_config(grid, device_grid, nb, m_tiles, k_tiles, n_tiles, per_core_m):
    """MatmulMultiCoreReuseProgramConfig of a [nb, M, K] @ [nb, K, N] prefix matmul with one output block of
    per_core_m x n_tiles tiles per core, or None (ttnn default) when the blocks do not fit one per core of grid."""
    gx, gy = grid
    if gx > device_grid.x or gy > device_grid.y or m_tiles % per_core_m:
        return None
    if nb * (m_tiles // per_core_m) > gx * gy:
        return None
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=k_tiles,
        out_subblock_h=next(h for h in (4, 2, 1) if per_core_m % h == 0),
        out_subblock_w=1,
        per_core_M=per_core_m,
        per_core_N=n_tiles,
    )


def _shared_blocked_prefix(mesh_device, C, block):
    key = (mesh_device.id(), C, block)
    holder = _BLOCKED_PREFIX_CACHE.get(key)
    if holder is None or holder.mesh_device is not mesh_device:
        holder = _SharedBlockedPrefix(mesh_device, C, block)
        _BLOCKED_PREFIX_CACHE[key] = holder
    return holder


class RoutedWeightsUnavailable(RuntimeError):
    """Neither HF expert weights nor a complete routed-weight cache: the routed path cannot be built."""


def _bias_dims(num_experts, hidden_size, intermediate_size, state_dict):
    gate_up_bias = state_dict["gate_up_proj_bias"].reshape(num_experts, 2 * intermediate_size)
    gate = gate_up_bias[..., ::2].reshape(num_experts, intermediate_size)
    up = gate_up_bias[..., 1::2].reshape(num_experts, intermediate_size)
    down = state_dict["down_proj_bias"].reshape(num_experts, hidden_size)
    return {"gate": gate, "up": up, "down": down}


# DFLASH_KVX=1: the per-chunk-length constants that depend only on (C, top-k, rows, groups) (row_init / pair_token and
# their split-scatter fp32 copies: zeros and arange, only read by ttnn.scatter) are one copy per mesh shared by every
# layer instead of one per layer (row_init_g alone is 32 x 4C fp32 = 16.8 MB per device at C = 32768: ~3.6 GB per
# device over 24 layers and the warmup's chunk lengths). Same values: bit-identical.
KVX_SHARED_CONSTS = os.environ.get("DFLASH_KVX", "0") == "1"
_SHARED_CHUNK_CONSTS = {}


class RoutedPrefillExperts:
    """Top-k routed prefill experts over the columns of a 1xN mesh: local expert parallelism with weights of their own
    (EP mode), or every expert's TP shard read from the fused decode's expert streams (TP mode, decode_weights) or from
    the batched decode's dense expert weights (dense TP mode, dense_weights)."""

    def __init__(
        self,
        mesh_device,
        hf_config,
        state_dict,
        ccl_manager,
        mesh_config,
        tensor_cache_path=None,
        layer_idx=None,
        decode_weights=None,
        dense_weights=None,
    ):
        """decode_weights: the fused decode's DecodeExpertWeights (experts/weights.py) of this layer; when
        routed_tp_stream_supported, the experts read them (TP mode) and state_dict is not used.
        dense_weights: the batched decode's DenseDecodeExpertWeights of this layer; when routed_tp_dense_supported (and
        not TP mode), the experts read them (dense TP mode) and state_dict is not used."""
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.mesh_config = mesh_config
        self.num_experts = hf_config.num_local_experts
        self.top_k = hf_config.num_experts_per_tok
        self.hidden_size = hf_config.hidden_size
        self.intermediate_size = hf_config.intermediate_size
        self.num_devices = mesh_device.shape[1]
        self.dispatch_group_size = 1
        self.num_dispatch_groups = self.num_devices
        self.tp_stream = routed_tp_stream_supported(layer_idx, decode_weights)
        self.tp_dense = not self.tp_stream and routed_tp_dense_supported(dense_weights)
        # Either TP mode: every device runs every expert on its TP shard of the intermediate dimension.
        self.tp_mode = self.tp_stream or self.tp_dense
        # Dtype of the per-device partial sums the closing all-reduce / reduce-scatter adds. TP mode: bfloat16. Every
        # device's partial is a sum over a quarter of every expert's intermediate columns, and those partials largely
        # cancel, so rounding each to bf8 before the sum cost accuracy (v4 KL 0.1050 bf8 vs 0.0741 bf16, 8K window
        # 1.24x vs 0.60x the reference); EP mode partials are whole experts and stay bf8.
        self.out_dtype = ttnn.bfloat16 if self.tp_mode else ttnn.bfloat8_b
        if self.tp_mode:
            assert mesh_config.decode.tp == self.num_devices, "TP mode needs the decode weights sharded over the row"
        # TP mode: every expert is local (its TP shard) on every device.
        self.experts_per_chip = self.num_experts if self.tp_mode else self.num_experts // self.num_devices
        # Extra unified_routed_expert_moe arguments of the TP mode (the page-table weights); empty in EP mode.
        self._table_kwargs = {}
        self.chunk_size = routed_prefill_chunk(self.tp_mode)
        # L1 address the expert op's circular buffers must end below (0: the whole L1); set by Model.set_prefill_l1_end
        # when buffers stay resident in L1 (DFlash), so the op fits its blocking around them.
        self.l1_end = 0
        # Bytes of L1 per device a caller keeps resident below the model's own buffers (DFlash; set_prefill_l1_end):
        # the L1 transient caps below (ROUTED_*_L1_CAP_BYTES, the combine block) were sized without it and shrink by it.
        self.l1_held = 0
        self.min_seq = routed_prefill_min_seq()
        self.num_links = 1
        self.weights_dtype = dense_weights.gate.dtype if self.tp_dense else routed_weights_dtype(layer_idx)
        # GPT_OSS_PREFILL_GPTQ: the bfloat4_b layers read the decode experts' GPTQ weights in transposed tiles. The
        # dense TP mode reads the batched decode's own weights, in transposed tiles when they hold the GPTQ experts
        # (DenseDecodeExpertWeights.tile_transposed).
        if self.tp_dense:
            self.weights_tile_transposed = dense_weights.tile_transposed
        else:
            self.weights_tile_transposed = prefill_gptq_enabled() and self.weights_dtype == ttnn.bfloat4_b
        self.weights_tile = _weights_tile(self.weights_tile_transposed)
        # The GPTQ source as given (a local directory or a pinned hf:// location): it names the cache files, and is
        # resolved (downloaded) only when the weights are loaded, so a complete cache needs no Hub access.
        gptq_spec = ""
        if self.weights_tile_transposed and not self.tp_mode:
            gptq_spec = setting("GPT_OSS_DECODE_SPLIT_ROUND_DIR").strip()
            assert (
                gptq_spec and layer_idx is not None
            ), f"{PREFILL_GPTQ_ENV}=1 needs GPT_OSS_DECODE_SPLIT_ROUND_DIR (the GPTQ experts) and the layer index"
        # Slot v (device v // experts_per_chip, local slot v % experts_per_chip) holds expert expert_order[v]; None is
        # the identity order. The ids this module receives are slot ids: the MLP routes with a router whose output
        # column v is expert expert_order[v] (TopKRouter.with_expert_order), so the dispatch / global-index tables and
        # the contiguous per-device regions of offset_cumsum stay the identity; only the weights follow the order
        # (_load_weights_ordered). Mapping HF ids to slot ids on device instead (tables in HF ids) needs offset_cumsum
        # regions over all E experts, 32*(E - E/N) more dispatch rows: measured +0.6 ms TTFT at 128, +1.5 ms at 512.
        # (TP mode: every device holds every expert's shard, so there is no placement.)
        self.expert_order = None if self.tp_mode else routed_expert_order(layer_idx, self.num_experts, self.num_devices)

        # Device g's table row maps its own experts [g*E/N, (g+1)*E/N) to chip g and every other expert to -1: the
        # histogram mask of masked_bincount and the non-local skip of post_combine_reduce. Each pair is computed
        # once, on the device holding its expert. Width E + 1 (padding sentinel column). Per device: (1, E + 1).
        # TP mode: every expert is local on every device (each device computes every pair on its shard; no slot is
        # skipped). Its histogram table counts on device 0 only: offset_cumsum sums the histograms over the row, so
        # the totals and the regions (one group of all E experts) are then those of one device's pairs, the same on
        # every device.
        dispatch_table = torch.full((self.num_devices, self.num_experts + 1), -1, dtype=torch.int32)
        for g in range(self.num_devices):
            dispatch_table[g, g * self.experts_per_chip : (g + 1) * self.experts_per_chip] = g
        count_table = dispatch_table
        if self.tp_mode:
            dispatch_table = torch.full((self.num_devices, self.num_experts + 1), -1, dtype=torch.int32)
            for g in range(self.num_devices):
                dispatch_table[g, : self.num_experts] = g
            count_table = torch.full((self.num_devices, self.num_experts + 1), -1, dtype=torch.int32)
            count_table[0, : self.num_experts] = 0
        self._consts = {}
        # TP mode: the fused routing program (tp_route.py) replaces masked_bincount / offset_cumsum / _pair_positions /
        # the dispatch scatter.
        self._tp_route = TpRoute(mesh_device, self.num_experts, self.top_k) if self.tp_mode else None
        # The [C, C] prefix-sum operators are shared across layers (per device: [chunk, chunk], plus [8192, 8192] for
        # chunks of at most ROUTED_PREFIX_TRI_SMALL tokens). Each is built on first use.
        self._prefix_tri = _shared_prefix_tri(mesh_device, self.chunk_size)
        self._prefix_tri_small = _shared_prefix_tri(mesh_device, min(self.chunk_size, ROUTED_PREFIX_TRI_SMALL))
        # Blocked prefix operators per chunk length (strong references to the shared holders).
        self._blocked_prefix = {}
        # fp32 dest + L1 packer accumulation keep the integer prefix sums of _pair_positions exact across K blocks.
        self._prefix_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        # HiFi4 for the slot selector matmul: its fp32 operand holds expert ids up to E - 1, which LoFi would truncate.
        self._select_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)
        k, E = self.top_k, self.num_experts
        # Slot one-hots of all k slots at once, [C, k*E] (column block j = slot j): the selector [k, k*E] copies
        # index column j into block j (one nonzero term per output, exact), compared against the expert ids repeated
        # k times; the fold [k*E, E] sums the k blocks into per-token expert counts.
        select = torch.zeros(k, k * E)
        fold = torch.zeros(k * E, E)
        for j in range(k):
            select[j, j * E : (j + 1) * E] = 1.0
            fold[j * E : (j + 1) * E, :] = torch.eye(E)
        self.slot_select = ttnn.from_torch(
            select,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        self.slot_fold = ttnn.from_torch(
            fold,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        self.slot_expert_ids_f32 = ttnn.from_torch(
            torch.arange(E, dtype=torch.float32).repeat(k).reshape(1, k * E),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        self.expert_ids_f32 = ttnn.from_torch(
            torch.arange(self.num_experts, dtype=torch.float32).reshape(1, self.num_experts),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        self.local_mask_f32 = ttnn.from_torch(
            (dispatch_table[:, : self.num_experts] >= 0).to(torch.float32),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(None, 0)),
        )
        self.dispatch_table = ttnn.from_torch(
            dispatch_table,
            device=mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(None, 0)),
        )
        # masked_bincount's table (the dispatch table itself in EP mode)
        self.count_table = self.dispatch_table
        if count_table is not dispatch_table:
            self.count_table = ttnn.from_torch(
                count_table,
                device=mesh_device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(None, 0)),
            )
        if self.tp_mode:
            # local expert e is global expert e on every device: [N groups, 1 chip, E]
            idx_table = torch.arange(self.num_experts, dtype=torch.int32).repeat(self.num_devices, 1, 1)
        else:
            idx_table = ExpertMapping.create_global_expert_idx_table(
                experts_per_chip=self.experts_per_chip,
                dispatch_group_size=self.dispatch_group_size,
                num_dispatch_groups=self.num_dispatch_groups,
            )
        global_idx = ttnn.from_torch(
            idx_table,
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=get_ep_mesh_mapper(mesh_device),
        )
        self.global_expert_idx_table = ttnn.squeeze(ttnn.squeeze(global_idx, 0), 0)

        if self.tp_stream:
            self._init_tp_stream(decode_weights, decode_stream_kinds(layer_idx), tensor_cache_path)
            return
        if self.tp_dense:
            self._init_tp_dense(dense_weights)
            return

        cache_dir = None
        if tensor_cache_path is not None:
            cache_dir = Path(tensor_cache_path) / f"{ROUTED_CACHE_SUBDIR}{mesh_device.shape[0]}x{mesh_device.shape[1]}"
        self.cache_dir = cache_dir
        prefix = f"routed_v{ROUTED_EP_FILES_VERSION}"
        if self.weights_tile_transposed:
            # Own cache files per GPTQ source. The source as given, not its resolved path: a Hub location names its
            # pinned revision, and the resolved path also holds the machine's Hub cache root, which would give every
            # machine (and the shared CI cache) its own file names.
            # "_tt": the files hold transposed-tile tensors.
            prefix += "_tt" + hashlib.sha1(gptq_spec.rstrip("/").encode()).hexdigest()[:10]

        has_weights = bool(state_dict) and "gate_up_proj" in state_dict
        cache_hit = self._cache_complete(prefix)
        if has_weights and cache_dir is not None and not cache_hit:
            # A read-only cache (CI mounts the shared one read-only) cannot take the routed files: place the HF
            # weights without caching them.
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                writable = os.access(cache_dir, os.W_OK)
            except OSError:
                writable = False
            if not writable:
                logger.warning(f"Routed prefill weight cache {cache_dir} is not writable; loading without caching.")
                self.cache_dir = cache_dir = None
        if not has_weights and not cache_hit:
            raise RoutedWeightsUnavailable(
                f"Routed prefill expert weights are not cached in {cache_dir} and no HF expert weights were loaded. "
                f"Run once with GPT_OSS_FORCE_MODEL_LOAD=1 (or {ROUTED_PREFILL_ENV}=0 for the dense path)."
            )

        torch_weights = None
        # On a cache hit the loaders read the cached files (as without a state dict), so the host weights are not
        # prepared: that would also resolve (download) the GPTQ source.
        if has_weights and not cache_hit:
            from models.demos.gpt_oss_d_p.tt.moe.weights import prepare_routed_expert_weights

            weights_source = state_dict
            if self.weights_tile_transposed:
                # GPTQ weights (checkpoint channel order, HF layout); the biases stay the checkpoint's.
                from ..weight_source import resolve

                rw = torch.load(f"{resolve(gptq_spec)}/layer_{int(layer_idx)}.pt", weights_only=True)
                weights_source = dict(state_dict, gate_up_proj=rw["gate_up_proj"], down_proj=rw["down_proj"])
                del rw
            torch_weights, _ = prepare_routed_expert_weights(
                weights_source, self.num_experts, self.hidden_size, self.intermediate_size
            )
            del weights_source
        # TtRoutedExpert only loads/places the weights here (DRAM ND-sharded on Blackhole); forward calls
        # unified_routed_expert_moe directly so the per-expert token bound follows the chunk length.
        # Transposed tiles take the ordered loader in any order: TtRoutedExpert has no tile argument.
        if self.expert_order is None and not self.weights_tile_transposed:
            self.routed_expert = TtRoutedExpert(
                mesh_device=mesh_device,
                experts_per_chip=self.experts_per_chip,
                global_expert_idx_table=self.global_expert_idx_table,
                emb_dim=self.hidden_size,
                hidden_dim=self.intermediate_size,
                max_tokens=self.chunk_size,
                torch_weights=torch_weights,
                torch_biases=None,
                weights_dtype=self.weights_dtype,
                weight_cache_path=cache_dir,
                cache_name_prefix=prefix if cache_dir is not None else None,
                activation=ttnn.RoutedExpertActivation.SwiGluOai,
            )
        else:
            self.routed_expert = self._load_weights_ordered(torch_weights, prefix)
        del torch_weights
        self.gate_biases, self.up_biases, self.down_biases = self._load_biases(
            state_dict if has_weights else None, prefix
        )

    def _init_tp_stream(self, decode_weights, kinds, tensor_cache_path):
        """TP mode: the page table over the decode streams' rounded parts (stream_pages.py) and the bf16 biases."""
        from ..fused_decode.stream import EXPERT_BANK_ROT
        from . import stream_pages as sp

        E, H, tile = self.num_experts, self.hidden_size, ttnn.TILE_SIZE
        banks = self.mesh_device.dram_grid_size().x
        inter_pad = decode_weights.intermediate_padded
        assert H % tile == 0 and inter_pad % tile == 0, f"hidden {H} / padded intermediate {inter_pad} not whole tiles"
        layouts = {
            s: sp.split_stream_layout(s, kind, E, H, inter_pad, banks, EXPERT_BANK_ROT)
            for s, kind in zip(("gate_up", "down"), kinds)
        }
        streams = {"gate_up": decode_weights.gate_up_stream, "down": decode_weights.down_stream}
        for s, t in streams.items():
            shard = t.memory_config().shard_spec.shape
            assert t.dtype == ttnn.uint8 and shard[0] * shard[1] == layouts[s].bank_bytes, (
                f"decode {s} stream: {t.dtype}, {shard[0] * shard[1]} bytes per bank; the {layouts[s].kind} layout "
                f"has {layouts[s].bank_bytes}"
            )
        n_gu, n_dn = inter_pad // tile, H // tile
        table = sp.stream_page_table(layouts["gate_up"], layouts["down"], n_gu, n_dn)  # [E, 2 * (2 n_gu + n_dn)]
        sp.check_page_table(
            table,
            n_gu,
            n_dn,
            banks,
            layouts["gate_up"].k_tiles,
            layouts["down"].k_tiles,
            sp.BFP4_BYTES,
            sp.BFP4_BYTES,
            sp.BFP4_BYTES,
            layouts["gate_up"].bank_bytes,
            layouts["down"].bank_bytes,
        )
        # One page (row) per expert, the same table on every device (each device's streams have the same layout).
        self.weight_pages = ttnn.from_torch(
            sp.as_uint32_words(table),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self.weights_dtype = ttnn.bfloat4_b
        self.weights_tile_transposed = True  # the rounded parts' tiles are stored transposed
        self.weights_tile = _weights_tile(True)
        self.routed_expert = types.SimpleNamespace(gate_projs=[], up_projs=[], down_projs=[])
        self._table_kwargs = dict(
            weight_pages=self.weight_pages,
            gate_up_weight_source=streams["gate_up"],
            down_weight_source=streams["down"],
            gate_up_k_stride=sp.BFP4_BYTES,
            down_k_stride=sp.BFP4_BYTES,
            weights_n_gate_up=n_gu,
            weights_n_down=n_dn,
            weights_k_gate_up=layouts["gate_up"].k_tiles,
            weights_k_down=layouts["down"].k_tiles,
            weights_dtype=ttnn.bfloat4_b,
            weights_tile=self.weights_tile,  # the streams are bytes: their tile format is given here
        )
        self.cache_dir = None
        if tensor_cache_path is not None:
            rows, cols = self.mesh_device.shape
            self.cache_dir = Path(tensor_cache_path) / f"{ROUTED_TP_CACHE_SUBDIR}{rows}x{cols}"
        self.gate_biases, self.up_biases, self.down_biases = self._load_tp_biases(streams, layouts, table, n_gu, n_dn)

    def _init_tp_dense(self, dense):
        """Dense TP mode: the page table over the batched decode's dense expert weights (stream_pages.py
        dense_page_table, from the tensors' own shard specs) and per-expert bias copies of its dense biases."""
        from . import stream_pages as sp

        E, H, tile = self.num_experts, self.hidden_size, ttnn.TILE_SIZE
        banks = self.mesh_device.dram_grid_size().x
        il_pad = dense.intermediate_padded
        dtype = dense.gate.dtype
        tile_bytes = {ttnn.bfloat4_b: sp.BFP4_BYTES, ttnn.bfloat8_b: sp.BFP8_BYTES}[dtype]
        shard_tiles = {}
        for name, t, k in (("gate", dense.gate, H), ("up", dense.up, H), ("down", dense.down, E * il_pad)):
            mc = t.memory_config()
            spec = mc.shard_spec
            assert (
                t.dtype == dtype
                and t.layout == ttnn.TILE_LAYOUT
                and mc.buffer_type == ttnn.BufferType.DRAM
                and mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
                and spec is not None
                and spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
                and spec.shape[0] == k
                and spec.shape[1] % tile == 0
            ), f"dense decode {name}: {t.dtype} {t.layout} {mc}; the page table needs DRAM width-sharded {dtype} tiles"
            # shard i on DRAM bank i: the shard grid is (0, 0)..(banks - 1, 0) in row-major order
            ranges = [(r.start.x, r.start.y, r.end.x, r.end.y) for r in spec.grid.ranges()]
            assert ranges == [(0, 0, banks - 1, 0)], f"dense decode {name}: shard grid {spec.grid} is not the banks"
            shard_tiles[name] = spec.shape[1] // tile
        assert shard_tiles["gate"] == shard_tiles["up"], shard_tiles
        assert dense.gate.shape[-1] == E * il_pad and dense.down.shape[-2] == E * il_pad and H % tile == 0
        n_gu, n_dn = il_pad // tile, H // tile
        # gate and up are separate buffers with the same shard layout: the up entries are the gate entries' offsets
        # relative to up's own buffer (up_weight_source), so the op bounds them by up's allocation per bank.
        table = sp.dense_page_table(E, il_pad, H, shard_tiles["gate"], shard_tiles["down"], tile_bytes)
        sp.check_page_table(
            table,
            n_gu,
            n_dn,
            banks,
            H // tile,
            n_gu,
            shard_tiles["gate"] * tile_bytes,
            sp.dense_down_k_stride(E, shard_tiles["down"], tile_bytes),
            tile_bytes,
            (H // tile) * shard_tiles["gate"] * tile_bytes,  # a bank's shard: K tile rows x shard width
            (E * il_pad // tile) * shard_tiles["down"] * tile_bytes,
        )
        self.weight_pages = ttnn.from_torch(
            sp.as_uint32_words(table),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self.weights_tile_transposed = dense.tile_transposed  # (GPTQ experts: every tile stored transposed)
        self.weights_tile = _weights_tile(self.weights_tile_transposed)
        self.routed_expert = types.SimpleNamespace(gate_projs=[], up_projs=[], down_projs=[])
        # (the sources are read through the table only; keep them referenced here)
        self._dense_sources = (dense.gate, dense.up, dense.down)
        self._table_kwargs = dict(
            weight_pages=self.weight_pages,
            gate_up_weight_source=dense.gate,
            up_weight_source=dense.up,  # up is its own allocation: the table's up entries are relative to it
            down_weight_source=dense.down,
            gate_up_k_stride=shard_tiles["gate"] * tile_bytes,
            down_k_stride=sp.dense_down_k_stride(E, shard_tiles["down"], tile_bytes),
            weights_n_gate_up=n_gu,
            weights_n_down=n_dn,
            weights_k_gate_up=H // tile,
            weights_k_down=n_gu,
            weights_dtype=dtype,
            weights_tile=self.weights_tile,
        )
        self.cache_dir = None
        self.gate_biases, self.up_biases, self.down_biases = self._dense_tp_biases(dense, il_pad)

    def retarget_b1_kwargs(self, gate_up_stream, gu_kind, stream_inter_pad, down_bal, down_split, bal_plan):
        """(DFLASH_KVX) dense TP mode: the op arguments that read the same GPTQ tile values from the batch-1 model's
        weights instead of the batched decode's dense copies: gate / up from its gate|up decode stream (its rounded
        part: split_stream_layout of kind gu_kind, columns 0 .. n_gu - 1 of the stream_inter_pad padded shard) and down
        from the batch-1 verify's balanced down copy (experts/weights.py load_decode_down_bal: BFP4 tiles [E, C,
        seg_inter + 1] per bank; load_decode_down_bal_split (down_split): byte segments [p4][p2][r4], the rounded part
        r4). Same op, same column / K tile counts, the dense mode's biases: only the table and the sources change.
        Returns the new _table_kwargs (weight_pages a new device table)."""
        from ..fused_decode.stream import EXPERT_BANK_ROT
        from . import stream_pages as sp

        assert self.tp_dense and self.expert_order is None, "retarget_b1: dense TP mode, identity expert order"
        old = self._table_kwargs
        assert old["weights_dtype"] == ttnn.bfloat4_b and self.weights_tile_transposed, "GPTQ bfloat4_b dense weights"
        E, H = self.num_experts, self.hidden_size
        banks = self.mesh_device.dram_grid_size().x
        n_gu, n_dn = old["weights_n_gate_up"], old["weights_n_down"]
        k_gu, k_dn = old["weights_k_gate_up"], old["weights_k_down"]
        B4, B2 = sp.BFP4_BYTES, sp.BFP2_BYTES
        gl = sp.split_stream_layout("gate_up", gu_kind, E, H, stream_inter_pad, banks, EXPERT_BANK_ROT)
        assert gl.k_tiles == k_gu and n_gu <= gl.segs_per_expert // 2 * banks, (gl, k_gu, n_gu)
        sh = gate_up_stream.memory_config().shard_spec.shape
        assert gate_up_stream.dtype == ttnn.uint8 and sh[0] * sh[1] == gl.bank_bytes, (gate_up_stream.dtype, sh, gl)
        bank_cols, seg_inter = bal_plan
        assert seg_inter == k_dn and len(bank_cols) == banks, (bal_plan, k_dn)
        assert sum(n for _, n in bank_cols) >= n_dn
        C = max(n for _, n in bank_cols)
        if down_split:
            seg, part = 2 * (seg_inter + 1) * B4 + seg_inter * B2, (seg_inter + 1) * B4 + seg_inter * B2
        else:
            seg, part = (seg_inter + 1) * B4, 0
        dsh = down_bal.memory_config().shard_spec.shape
        dn_bank = dsh[0] * dsh[1] if down_bal.dtype == ttnn.uint8 else dsh[0] // 32 * B4
        assert dn_bank == E * C * seg and (down_bal.dtype == ttnn.uint8) == bool(down_split), (
            down_bal.dtype, dsh, E, C, seg, down_split)  # fmt: skip

        def dn_entry(e, n):
            for b, (c0, cnt) in enumerate(bank_cols):
                if c0 <= n < c0 + cnt:
                    return b, (e * C + n - c0) * seg + part
            raise AssertionError(f"down column {n} in no bank of {bank_cols}")

        rows = []
        for e in range(E):
            row = [sp.gate_up_entry(gl, e, n, False) for n in range(n_gu)]
            row += [sp.gate_up_entry(gl, e, n, True) for n in range(n_gu)]
            row += [dn_entry(e, n) for n in range(n_dn)]
            rows.append([v for entry in row for v in entry])
        table = torch.tensor(rows, dtype=torch.int64)
        sp.check_page_table(table, n_gu, n_dn, banks, k_gu, k_dn, B4, B4, B4, gl.bank_bytes, dn_bank)
        pages = ttnn.from_torch(
            sp.as_uint32_words(table),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        kw = dict(old)
        kw.pop("up_weight_source", None)
        kw.update(weight_pages=pages, gate_up_weight_source=gate_up_stream, down_weight_source=down_bal,
                  gate_up_k_stride=B4, down_k_stride=B4)  # fmt: skip
        return kw

    def dense_kwargs(self, gate, up, down):
        """(DFLASH_KVX check) the dense TP mode's own op arguments with loaded dense gate / up / down."""
        kw = dict(self._table_kwargs)
        kw.update(gate_up_weight_source=gate, up_weight_source=up, down_weight_source=down)
        return kw

    def _dense_tp_biases(self, dense, il_pad):
        """Dense TP mode: one (1, N) bf16 TILE bias per expert and projection, copied on device from the dense decode
        biases (gate / up: row 0 of [32, E * il_pad], expert e's column tiles t * E + e (dense_layout.py expert_tile);
        down: row e of [E, H], zero off device 0), so the values are exactly those decode adds."""
        E, H = self.num_experts, self.hidden_size
        T = il_pad // ttnn.TILE_SIZE
        dram = ttnn.DRAM_MEMORY_CONFIG
        out = {}

        def by_expert(rm):
            # row 0's column tiles [T, E] (interleaved) -> rows [E, T * 32]: expert e's columns in row e (a copy)
            row = ttnn.slice(rm, [0, 0, 0, 0], [1, 1, 1, E * il_pad], memory_config=dram)
            row = ttnn.permute(ttnn.reshape(row, (1, T, E, ttnn.TILE_SIZE)), (0, 2, 1, 3), memory_config=dram)
            return ttnn.reshape(row, (1, 1, E, il_pad))

        # (projection, source, width, (row, first column) of expert e in the by-expert rows)
        for proj, src, width, at in (
            ("gate", dense.gate_bias, il_pad, lambda e: (e, 0)),
            ("up", dense.up_bias, il_pad, lambda e: (e, 0)),
            ("down", dense.down_bias, H, lambda e: (e, 0)),
        ):
            assert src.layout == ttnn.TILE_LAYOUT  # (rm is then a new tensor, freed below)
            rm = ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
            if proj != "down":
                rm_e = by_expert(rm)
                ttnn.deallocate(rm)
                rm = rm_e
            out[proj] = []
            for e in range(E):
                r, c = at(e)
                piece = ttnn.reshape(
                    ttnn.slice(rm, [0, 0, r, c], [1, 1, r + 1, c + width], memory_config=dram), (1, width)
                )
                out[proj].append(ttnn.to_layout(piece, ttnn.TILE_LAYOUT, memory_config=dram))
                ttnn.deallocate(piece)
            ttnn.deallocate(rm)
        return out["gate"], out["up"], out["down"]

    def _load_tp_biases(self, streams, layouts, table, n_gu, n_dn):
        """TP mode: one (1, N) bf16 TILE bias per expert and projection (gate / up: this device's n_gu * 32 padded
        intermediate columns; down: hidden, zero except on device 0), holding the values decode adds. Cached under their
        own names; without the cache files they are unpacked from the streams (_tp_stream_bias_values), so a warm start
        needs no HF weights."""
        E = self.num_experts
        rows, cols = self.mesh_device.shape
        projs = ("gate", "up", "down")
        # The values depend on the checkpoint biases (the cache directory), the neuron orders and the padding.
        key = "|".join([str(n_gu), str(n_dn), str(layouts["gate_up"].banks)])
        prefix = f"routed_tp_v{ROUTED_TP_FILES_VERSION}_" + hashlib.sha1(key.encode()).hexdigest()[:10]
        names = None
        if self.cache_dir is not None:
            names = {(e, p): str(self.cache_dir / f"{prefix}.local_{e}_{p}_bias") for e in range(E) for p in projs}
        cached = names is not None and all(
            os.path.isfile(f"{n}_dtype_BFLOAT16_layout_TILE.tensorbin") for n in names.values()
        )
        values = None
        if not cached:
            values = self._tp_stream_bias_values(streams, layouts, table, n_gu, n_dn)
            if names is not None:
                try:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    writable = os.access(self.cache_dir, os.W_OK)
                except OSError:
                    writable = False
                if not writable:
                    logger.warning(f"Routed prefill bias cache {self.cache_dir} is not writable; loading without it.")
                    names = None
        mapper = ExpertMapping.get_weights_mesh_mapper(self.mesh_device)
        out = {p: [] for p in projs}
        for e in range(E):
            for p in projs:
                stacked = None
                if values is not None:  # [devices, E, W] -> [rows, cols, 1, W], device (0, d) = TP shard d
                    stacked = values[p][:, e].reshape(rows, cols, 1, -1).to(torch.bfloat16)
                t = ttnn.as_tensor(
                    stacked,
                    device=self.mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=mapper,
                    cache_file_name=None if names is None else names[(e, p)],
                )
                out[p].append(ttnn.squeeze(ttnn.squeeze(t, 0), 0))
        return out["gate"], out["up"], out["down"]

    def _tp_stream_bias_values(self, streams, layouts, table, n_gu, n_dn):
        """{gate, up: [devices, E, n_gu * 32], down: [devices, E, n_dn * 32]} float32: the bias decode adds per column,
        unpacked on the host from each device's stream bytes (the rounded part's bias tile, stream_pages.py)."""
        from ..fused_decode import mxfp4_split as ms
        from . import stream_pages as sp

        E = self.num_experts
        banks = layouts["gate_up"].banks
        gate_e, up_e, down_e = sp.table_entries(table, n_gu, n_dn)
        vals = {"gate": [], "up": [], "down": []}
        for s, blocks in (("gate_up", (("gate", gate_e), ("up", up_e))), ("down", (("down", down_e),))):
            # [devices, rows, banks * 64] uint8 (experts/weights.py _split_stream_tensor), mesh column = TP shard
            host = ttnn.to_torch(streams[s], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh_device, dim=1))[0]
            for h in host:
                bank_bytes = sp.bank_bytes_from_host(h.reshape(-1, h.shape[-1]), banks)
                for proj, entries in blocks:
                    v = sp.stream_column_biases(bank_bytes, entries, layouts[s].k_tiles, ms.unpack_bfp)
                    vals[proj].append(v.reshape(E, -1))
            del host
        out = {p: torch.stack(v) for p, v in vals.items()}
        # Row-parallel down: decode adds the down bias on the first TP device only, so the closing sum adds it once.
        assert not out["down"][1:].any(), "decode down stream holds a non-zero bias off device 0"
        return out

    def _cache_complete(self, prefix):
        if self.cache_dir is None or not self.cache_dir.is_dir():
            return False
        names = {p.name for p in self.cache_dir.iterdir()}
        dtype = self.weights_dtype.name
        for e in range(self.experts_per_chip):
            for proj in ("gate", "up", "down"):
                stem = f"{prefix}.local_{e}_{proj}_dtype_{dtype}_"
                if not any(n.startswith(stem) and n.endswith(".tensorbin") for n in names):
                    return False
            for proj in ("gate", "up", "down"):
                stem = f"{prefix}.local_{e}_{proj}_bias_dtype_BFLOAT16_"
                if not any(n.startswith(stem) and n.endswith(".tensorbin") for n in names):
                    return False
        return True

    def _place_ordered(self, host_slots, memory_config, order=None):
        """Identity-order host tensors -> device tensors in `order` (default self.expert_order).

        host_slots[e]: multi-device host tensor of local slot e in the identity order (device d's shard is expert
        d * epc + e, the cached layout). Device d's slot e of the result holds expert expert_order[d * epc + e]: its
        shard is moved as stored (no dequantize / requantize), so the bytes are those of the identity cache."""
        epc = self.experts_per_chip
        shards = [ttnn.get_device_tensors(t) for t in host_slots]
        out = []
        for e in range(epc):
            per_device = []
            for d in range(self.num_devices):
                o = (order if order is not None else self.expert_order)[d * epc + e]
                per_device.append(shards[o % epc][o // epc])
            t = ttnn.from_host_shards(per_device, self.mesh_device.shape)
            t = ttnn.squeeze(ttnn.squeeze(t, 0), 0)
            mem = memory_config(t) if callable(memory_config) else memory_config
            out.append(ttnn.to_device(t, self.mesh_device, memory_config=mem))
        return out

    def _load_weights_ordered(self, torch_weights, prefix):
        """Routed expert weights in self.expert_order (gate_projs / up_projs / down_projs like TtRoutedExpert).

        With a cache directory the identity-order cache files are the source (written from the HF weights first if
        missing, exactly as TtRoutedExpert writes them) and their per-device shards are regrouped on host, so one
        cache serves every placement. Without one, the HF weights are permuted and placed directly."""
        rows, cols = self.mesh_device.shape
        epc = self.experts_per_chip
        order = self.expert_order if self.expert_order is not None else list(range(self.num_experts))
        if self.cache_dir is None and not self.weights_tile_transposed:
            assert torch_weights is not None, "routed weights need HF weights or a cache directory"
            te = TtRoutedExpert(
                mesh_device=self.mesh_device,
                experts_per_chip=epc,
                global_expert_idx_table=self.global_expert_idx_table,
                emb_dim=self.hidden_size,
                hidden_dim=self.intermediate_size,
                max_tokens=self.chunk_size,
                torch_weights=[torch_weights[o] for o in order],
                torch_biases=None,
                weights_dtype=self.weights_dtype,
                weight_cache_path=None,
                cache_name_prefix=None,
                activation=ttnn.RoutedExpertActivation.SwiGluOai,
            )
            return types.SimpleNamespace(gate_projs=te.gate_projs, up_projs=te.up_projs, down_projs=te.down_projs)
        mapper = ExpertMapping.get_weights_mesh_mapper(self.mesh_device)
        nd_sharded = ttnn.device.is_blackhole(self.mesh_device)  # TtRoutedExpert's default placement

        def weight_mem(t):
            return routed_expert_weight_memory_config(self.mesh_device, t.shape[-1], dram_nd_sharded=nd_sharded)

        placed = {}
        for proj in ("gate", "up", "down"):
            host_slots = []
            for e in range(epc):
                stacked = None
                if torch_weights is not None:
                    g, u, d = ExpertMapping.gather_weights_for_mesh_distribution(torch_weights, e, rows, cols, epc)
                    ws = {"gate": g, "up": u, "down": d}[proj]
                    stacked = torch.stack([w.T.contiguous() for w in ws], dim=0)
                    stacked = stacked.reshape(rows, cols, stacked.shape[1], stacked.shape[2])
                assert stacked is not None or self.cache_dir is not None, "routed weights need HF weights or a cache"
                host_slots.append(
                    ttnn.as_tensor(
                        stacked,
                        mesh_mapper=mapper,
                        layout=ttnn.TILE_LAYOUT,
                        dtype=self.weights_dtype,
                        cache_file_name=None
                        if self.cache_dir is None
                        else str(self.cache_dir / f"{prefix}.local_{e}_{proj}"),
                        tile=self.weights_tile,
                    )
                )
                del stacked
            placed[proj] = self._place_ordered(host_slots, weight_mem, order)
            del host_slots
            # The op reads whether the tiles are transposed from the tensors: a placement step that dropped the tile
            # would make it read the transposed bytes as normal tiles (wrong values, no error).
            for w in placed[proj]:
                assert w.tile.transpose_within_face == self.weights_tile_transposed, (proj, w.tile)
        return types.SimpleNamespace(gate_projs=placed["gate"], up_projs=placed["up"], down_projs=placed["down"])

    def _load_biases(self, state_dict, prefix):
        """One (1, N) bf16 TILE bias per local expert and projection, placed like the routed weights (cached in the
        identity order; a non-identity expert_order regroups the cached shards, see _place_ordered)."""
        rows, cols = self.mesh_device.shape
        mapper = ExpertMapping.get_weights_mesh_mapper(self.mesh_device)
        biases = None
        if state_dict is not None:
            biases = _bias_dims(self.num_experts, self.hidden_size, self.intermediate_size, state_dict)
        order = self.expert_order
        # Ordered with a cache: identity host tensors first (the cache files), regrouped below.
        regroup = order is not None and self.cache_dir is not None
        host = {"gate": [], "up": [], "down": []}
        out = {"gate": [], "up": [], "down": []}
        for e in range(self.experts_per_chip):
            for proj in ("gate", "up", "down"):
                stacked = None
                if biases is not None:
                    per_device = []
                    for row in range(rows):
                        for col in range(cols):
                            g = ExpertMapping.get_global_expert_idx(
                                group=col,
                                chip=row,
                                local_expert=e,
                                experts_per_chip=self.experts_per_chip,
                                dispatch_group_size=rows,
                                num_dispatch_groups=cols,
                            )
                            if order is not None and not regroup:
                                g = order[g]  # no cache: place the permuted biases directly
                            per_device.append(biases[proj][g].reshape(1, -1))
                    stacked = torch.stack(per_device, dim=0)
                    stacked = stacked.reshape(rows, cols, 1, stacked.shape[-1]).to(torch.bfloat16)
                cache_name = None
                if self.cache_dir is not None:
                    cache_name = str(self.cache_dir / f"{prefix}.local_{e}_{proj}_bias")
                tt = ttnn.as_tensor(
                    stacked,
                    device=None if regroup else self.mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=mapper,
                    cache_file_name=cache_name,
                )
                if regroup:
                    host[proj].append(tt)
                else:
                    out[proj].append(ttnn.squeeze(ttnn.squeeze(tt, 0), 0))
        if regroup:
            for proj in ("gate", "up", "down"):
                out[proj] = self._place_ordered(host[proj], ttnn.DRAM_MEMORY_CONFIG)
        return out["gate"], out["up"], out["down"]

    def supports(self, shape):
        """Whether a prefill input of this shape ([..., S, H]) takes the routed path: one sequence (every leading
        dim 1, so the S rows are the S tokens of batch 1), S >= min_seq and S % 64 == 0. Otherwise dense."""
        dims = [shape[i] for i in range(len(shape))]
        if len(dims) < 2 or math.prod(dims[:-2]) != 1:
            return False
        seq_len = dims[-2]
        return seq_len >= self.min_seq and seq_len % ROUTED_PREFILL_SEQ_MULTIPLE == 0

    def _routing(self, indices):
        """Per-expert dispatch offsets, token counts and region offsets of this device's experts.

        indices: [C, k] uint16 TILE. masked_bincount counts only this device's experts (dispatch table mask);
        offset_cumsum gathers the histograms over the mesh row, where the other devices contribute zero to them."""
        hist = ttnn.experimental.deepseek_prefill.masked_bincount(
            indices, self.count_table, self.num_experts, self.top_k
        )
        offsets, counts, region_offsets, all_offsets = ttnn.experimental.deepseek_prefill.offset_cumsum(
            hist,
            cluster_axis=1,
            num_links=self.num_links,
            experts_per_chip=self.experts_per_chip,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(hist)
        ttnn.deallocate(all_offsets)
        return offsets, counts, region_offsets

    def _chunk_constants(self, C):
        """Per-chunk-length constant tensors (built once per C, < 0.3 MiB per device at C = 8192). The [C, C] prefix
        operator is not here: it is one shared [chunk, chunk] constant (_SharedPrefixTri)."""
        consts = self._consts.get(C)
        if consts is not None:
            return consts
        k = self.top_k
        # Buffer rows: the local experts' tile-aligned regions take at most k*C + 32*(E_local - 1) rows (the
        # alignment pads of E_local regions sum to a multiple of 32 below 32*E_local); one spare tile follows.
        spare = k * C + ttnn.TILE_SIZE * (self.experts_per_chip - 1)
        rows = spare + ttnn.TILE_SIZE
        if self._tp_route is not None:
            # TP mode: tp_route.py builds the pair rows and the row -> token table itself; the device tensors below are
            # EP mode's only (about 18 MB per layer at C = 32768, never read here)
            consts = {"rows": rows, "spare": spare}
            self._consts[C] = consts
            return consts
        # Scatter order is slot-major (pair r = slot * C + token), so the token of pair r is r mod C.
        pair_token = torch.arange(k * C, dtype=torch.int32).remainder(C).reshape(1, k * C)
        split = C >= ROUTED_SCATTER_SPLIT_MIN_C
        consts = {
            "rows": rows,
            "spare": spare,
            "scatter_groups": ROUTED_SCATTER_GROUPS if split else 1,
            "pair_token": ttnn.from_torch(
                pair_token,
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            ),
            "row_init": ttnn.from_torch(
                torch.zeros(1, rows, dtype=torch.int32),
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            ),
        }
        if split:
            G = ROUTED_SCATTER_GROUPS
            fp32_rm = dict(
                device=self.mesh_device,
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
            # Token ids < 2^24 are exact in fp32; group g holds pairs [g*k*C/G, (g+1)*k*C/G) of the slot-major order.
            consts["pair_token_g"] = ttnn.from_torch(pair_token.reshape(G, k * C // G).to(torch.float32), **fp32_rm)
            consts["row_init_g"] = ttnn.from_torch(torch.zeros(G, rows, dtype=torch.float32), **fp32_rm)
        # Region start of the non-local experts: the spare tile, [1, E] fp32 per device ((1 - local) * spare).
        nonlocal_f32 = ttnn.rsub(self.local_mask_f32, 1.0)
        consts["nonlocal_spare"] = ttnn.mul(nonlocal_f32, float(spare))
        ttnn.deallocate(nonlocal_f32)
        if KVX_SHARED_CONSTS:
            key = (id(self.mesh_device), C, k, rows, consts["scatter_groups"])
            names = [n for n in ("pair_token", "row_init", "pair_token_g", "row_init_g") if n in consts]
            shared = _SHARED_CHUNK_CONSTS.get(key)
            if shared is None:
                _SHARED_CHUNK_CONSTS[key] = {n: consts[n] for n in names}
            else:
                for n in names:
                    ttnn.deallocate(consts[n])
                    consts[n] = shared[n]
        self._consts[C] = consts
        return consts

    def _exclusive_prefix(self, per_token, C):
        """[C, E] fp32 0/1 -> [C, E] fp32, row t = sum of rows < t (exact integers).

        C a multiple of ROUTED_PREFIX_BLOCK (b), at least 2 blocks: per block i (nb = C / b), the prefix inside the
        block (tri [nb, b, b] @ per_token as [nb, b, E]) plus the exclusive prefix of the block totals, broadcast over
        the block's rows. Measured at C = 16384 on one BH device: 0.44 ms vs 0.82 ms for the [C, C] matmul (b = 512;
        b = 256: 0.48, b = 128: 0.56). A [nb, 1, C] @ [C, E] matmul for the earlier blocks instead runs its K = C on
        one core: 4.1 ms.

        Otherwise one multi-core matmul with the strictly lower-triangular [C, C] ones matrix; a chunk shorter than its
        shared [Cmax, Cmax] operator uses a transient copy of the top-left [C, C] block."""
        b = ROUTED_PREFIX_BLOCK
        E = per_token.shape[-1]
        mm = dict(
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self._prefix_compute_config,
        )
        if C % b == 0 and C >= 2 * b:
            holder = self._blocked_prefix.get(C)
            if holder is None:
                holder = self._blocked_prefix[C] = _shared_blocked_prefix(self.mesh_device, C, b)
            tri, ones, tri_blocks = holder.get()
            nb = C // b
            per_block = ttnn.reshape(per_token, (nb, b, E))
            device_grid = self.mesh_device.compute_with_storage_grid_size()
            bt, et = b // ttnn.TILE_SIZE, -(-E // ttnn.TILE_SIZE)
            within_pc = _prefix_bmm_config(_PREFIX_WITHIN_GRID, device_grid, nb, bt, bt, et, _PREFIX_WITHIN_PCM)
            totals_pc = _prefix_bmm_config(_PREFIX_TOTALS_GRID, device_grid, nb, 1, bt, et, 1)
            # [nb, b, E]: pairs from earlier tokens of the same block
            within = ttnn.matmul(tri, per_block, program_config=within_pc, **mm)
            totals = ttnn.matmul(ones, per_block, program_config=totals_pc, **mm)  # [nb, 1, E]: pairs per block
            totals = ttnn.reshape(totals, (nb, E))
            # Block totals reach b, so this operand needs more than LoFi's mantissa bits (HiFi4, as the slot selector).
            earlier = ttnn.matmul(
                tri_blocks,
                totals,
                dtype=ttnn.float32,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self._select_compute_config,
            )  # [nb, E]: pairs from all earlier blocks
            ttnn.deallocate(totals)
            earlier = ttnn.reshape(earlier, (nb, 1, E))
            before = ttnn.add(within, earlier, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(within)
            ttnn.deallocate(earlier)
            return ttnn.reshape(before, (C, E))
        assert C <= self._prefix_tri.cmax, f"chunk of {C} tokens exceeds the prefix operator ({self._prefix_tri.cmax})"
        holder = self._prefix_tri_small if C <= self._prefix_tri_small.cmax else self._prefix_tri
        tri = holder.get()
        tri_c = tri if C == holder.cmax else ttnn.slice(tri, (0, 0), (C, C))
        before = ttnn.matmul(tri_c, per_token, **mm)
        if tri_c is not tri:
            ttnn.deallocate(tri_c)
        return before

    def _pair_positions(self, indices, region_offsets, consts):
        """Dispatch-buffer row of every (token, slot) pair, uint32 ROW_MAJOR, in two orders: token-major [C, k] (the
        combine gather index) and slot-major [G, k*C/G] (pair r = slot * C + token in row-major order, the scatter
        index; G = consts["scatter_groups"]).

        Local pair (t, j) of expert e: region_offsets[e] + #pairs of e from tokens < t (a token's k experts are
        distinct, so this is the pair's rank within e's region). Non-local pairs: the spare tile. All arithmetic is
        fp32 on integers < 2^24, so it is exact."""
        C = indices.shape[-2]
        k = self.top_k
        E = self.num_experts
        idx_f = ttnn.typecast(indices, ttnn.float32)
        # Region start per expert: region_offsets for local experts, the spare tile for the others. A non-local pair
        # then lands on the spare tile through the same lookup below (its expert's per-token count is masked to 0).
        region = ttnn.typecast(ttnn.to_layout(region_offsets, ttnn.TILE_LAYOUT), ttnn.float32)  # [1, E]
        region = ttnn.mul(region, self.local_mask_f32, output_tensor=region)
        region = ttnn.add(region, consts["nonlocal_spare"], output_tensor=region)
        slot_idx = ttnn.matmul(
            idx_f,
            self.slot_select,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self._select_compute_config,
        )  # [C, k*E]: block j holds index column j
        ttnn.deallocate(idx_f)
        onehot = ttnn.eq(slot_idx, self.slot_expert_ids_f32, output_tensor=slot_idx)  # [C, k*E] 0/1
        per_token = ttnn.matmul(
            onehot,
            self.slot_fold,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self._prefix_compute_config,
        )  # [C, E]: pairs of each expert per token (0/1)
        per_token = ttnn.mul(per_token, self.local_mask_f32, output_tensor=per_token)  # local experts only
        # Exclusive prefix over tokens (pairs of e from earlier tokens). Operands are 0/1 (exact in bf4 / tf32) and the
        # sums (< C, 2^14 at the default chunk) accumulate in the fp32 dest, so the result is exact either way.
        before = self._exclusive_prefix(per_token, C)
        ttnn.deallocate(per_token)
        base = ttnn.add(before, region, output_tensor=before)
        ttnn.deallocate(region)
        ttnn.deallocate(onehot)
        # Pair (t, j) reads base[t, indices[t, j]] (its expert's column): one gather instead of a per-slot one-hot
        # mask, row sum and concat (each row of a slot's one-hot block has exactly one 1, so the same value).
        pos = ttnn.gather(base, -1, index=indices)  # [C, k] fp32 TILE
        ttnn.deallocate(base)
        pos = ttnn.typecast(pos, ttnn.uint32)
        # Slot-major copy via a tile transpose: [k, C] row-major is k long rows, so the flatten to [1, k*C] is cheap
        # (the token-major [C, k] -> [1, k*C] reshape copies C 16-byte rows and cost 3.3 ms per layer at 8K).
        pos_t = ttnn.transpose(pos, -2, -1)  # [k, C]
        G = consts["scatter_groups"]
        pos_sm = ttnn.reshape(ttnn.to_layout(pos_t, ttnn.ROW_MAJOR_LAYOUT), (G, k * C // G))
        ttnn.deallocate(pos_t)
        pos_tm = ttnn.to_layout(pos, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(pos)
        return pos_tm, pos_sm

    def _chunk(self, x, indices, weights, out=None, out_start=0, block_tokens=None, reduce_block=None, fuse_rs=None):
        """Partial MoE output of this device's experts for one chunk.
        block_tokens / reduce_block (batched TP prefill): combine block_tokens rows at a time and return
        reduce_block(block, rows) of each block instead of the blocks (the block is freed after).
        fuse_rs = (cluster axis, links) (URX_FUSE_RS_MIN, one block, no out): returns [the reduce-scattered
        [1, 1, C / N, H] DRAM rows] from the combine fused with the ring reduce-scatter, as ring_reduce_scatter would.

        x: [1, 1, C, H] (any float dtype, TILE); indices: [C, k] uint16 TILE; weights: [C, k] bf16 TILE.
        Returns the [1, 1, Cs, H] bf8 TILE blocks of the output in token order (ROUTED_COMBINE_BLOCK tokens each, the
        last one shorter; zero rows where no top-k expert is local). With out ([1, 1, S, H] bf8, every block start
        _narrowable), the blocks are written to its rows out_start onward instead and the list is empty."""
        C = x.shape[-2]
        H = self.hidden_size
        k = self.top_k
        # A token picks k distinct experts, so one expert holds at most C pairs.
        max_tokens_per_expert = C

        _om(self.mesh_device, None)
        consts = self._chunk_constants(C)
        if self._tp_route is not None:
            # TP mode: counts, regions, pair rows and the row -> token table in one program (tp_route.py)
            counts, region_offsets, pos_tm, tok_of_row = self._tp_route(indices, consts["spare"])
        else:
            offsets, counts, region_offsets = self._routing(indices)
            ttnn.deallocate(offsets)
        idx_rm = ttnn.reshape(ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT), (1, C, k))
        w_rm = ttnn.to_layout(weights, ttnn.ROW_MAJOR_LAYOUT)
        if w_rm.dtype != ttnn.bfloat16:
            w_rm = ttnn.typecast(w_rm, ttnn.bfloat16)

        # Buffer row of every (token, slot) pair: its expert's region start + its rank among that expert's pairs
        # (token order); pairs whose expert is on another device point at the spare tile past all regions.
        if self._tp_route is None:
            pos_tm, pos_sm = self._pair_positions(indices, region_offsets, consts)  # [C, k] and [1, k*C] uint32 RM

        # Dispatch: buffer row -> source token (scatter of the pair's token index to its row); the expert op reads x
        # through it. Rows no pair writes (region padding, the spare tile) read token 0 (the split path: the spare row
        # reads another valid token): finite and never consumed.
        if self._tp_route is not None:
            pass  # (tok_of_row from tp_route)
        elif consts["scatter_groups"] == 1:
            tok_of_row = ttnn.scatter(consts["row_init"], -1, pos_sm, consts["pair_token"])
            ttnn.deallocate(pos_sm)
            tok_of_row = ttnn.to_layout(tok_of_row, ttnn.ROW_MAJOR_LAYOUT)
        else:
            # One scatter row (core) per pair group, each into its own zero-initialized copy of the buffer. A local
            # pair's row is unique, so exactly one copy holds its token and the others hold 0; the max over the
            # copies is that token (exact in fp32). Rows no pair writes stay 0. The spare row gets the largest token
            # among the non-local pairs instead of the last one written, a valid row of x either way; the expert op
            # reads only the expert regions, so it never consumes it.
            tok_g = ttnn.scatter(consts["row_init_g"], -1, pos_sm, consts["pair_token_g"])  # [G, rows] fp32
            ttnn.deallocate(pos_sm)
            tok_g_tile = ttnn.to_layout(tok_g, ttnn.TILE_LAYOUT)
            ttnn.deallocate(tok_g)
            tok_max = ttnn.max(tok_g_tile, dim=0, keepdim=True)  # [1, rows] fp32
            ttnn.deallocate(tok_g_tile)
            tok_u = ttnn.typecast(tok_max, ttnn.uint32)
            ttnn.deallocate(tok_max)
            tok_of_row = ttnn.to_layout(tok_u, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(tok_u)
        # The expert op reads each buffer row's x row through tok_of_row (x_row_index), straight from the token-ordered
        # row-major x: no dispatch gather writes the [k*C + pad, H] buffer (k copies of every token, 3/4 of its rows
        # never read). Measured at 8K: 230.7 -> 216.5 ms TTFT; x stays in DRAM (the op's contract) for the op.
        _om(self.mesh_device, "route")
        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        x_rm = ttnn.reshape(x_rm, (C, H))
        _om(self.mesh_device, "x_rm")
        # Fresh ROW_MAJOR bf16 buffer out (output_row_major): the op untilizes its down-matmul output itself, so the
        # combine reads rows with no untilize of the whole buffer. Rows outside the expert regions stay uninitialized
        # except the spare row (zero_output_row), the row every non-local pair points at.
        # TP mode (page-table weights): the model's own generic_op port of the op (routed_ffn/op.py, the same kernels);
        # EP mode (per-expert weight tensors): the ttnn op.
        expert_op = (
            routed_ffn_moe if self._table_kwargs else ttnn.experimental.deepseek_prefill.unified_routed_expert_moe
        )
        out_rm = expert_op(
            x_rm,
            region_offsets,
            counts,
            self.global_expert_idx_table,
            self.routed_expert.gate_projs,
            self.routed_expert.up_projs,
            self.routed_expert.down_projs,
            max_dispatched_tokens_per_expert=max_tokens_per_expert,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
            gate_biases=self.gate_biases,
            up_biases=self.up_biases,
            down_biases=self.down_biases,
            l1_end=self.l1_end,
            x_row_index=tok_of_row,
            output_row_major=True,
            zero_output_row=consts["spare"],
            **self._table_kwargs,
        )  # [rows, H] bf16 ROW_MAJOR
        _om(self.mesh_device, "experts")
        ttnn.deallocate(x_rm)
        ttnn.deallocate(tok_of_row)
        ttnn.deallocate(counts)
        ttnn.deallocate(region_offsets)
        # Combine, one token block (ROUTED_COMBINE_BLOCK) at a time: post_combine_reduce reads slot j of token t straight
        # from out_rm row pos[t, j] (no [Cs, k, H] gather copy), weights it and skips the non-local slots (dispatch
        # table -1; the spare row they point at is never read). The reduced [Cs, H] block stays in L1, so only its bf8
        # cast is written to DRAM. The op is the model's own generic_op port (combine/op.py, the same kernels), which
        # batches a token's expert rows in c_0 two tokens deep (ttnn main streams row-indexed reads one row at a time).
        Cs = block_tokens or self._combine_block(C)
        # A bf16 output (tensor-parallel experts) is the combine's own dtype: write the block straight to DRAM and use it
        # as the output, instead of an L1 block that no longer fits plus a bf16 -> bf16 "cast" (a full copy).
        same_dtype = self.out_dtype == ttnn.bfloat16
        part_mem = _l1_if_fits(Cs * H * 2, self.l1_held)
        pieces = []
        for s in range(0, C, Cs):
            e = min(s + Cs, C)
            if s == 0 and e == C:
                block = [(pos_tm, False), (w_rm, False), (idx_rm, False)]
            else:
                # Zero-copy row views where the block starts on DRAM bank 0 (every block start at the default size).
                block = [_row_view(pos_tm, 0, s, e - s), _row_view(w_rm, 0, s, e - s), _row_view(idx_rm, 1, s, e - s)]
            (pos_s, _), (w_s, _), (idx_s, _) = block
            if fuse_rs is not None:
                # URX_FUSE_RS: the ttnn op reads it (and its axis / links / chunks_per_sync) on each call
                assert s == 0 and e == C and out is None and reduce_block is None and same_dtype
                f_axis, f_links = fuse_rs
                os.environ.update(
                    URX_FUSE_RS="1", URX_FUSE_RS_AXIS=str(f_axis), URX_FUSE_RS_LINKS=str(f_links), URX_FUSE_RS_CPS="128"
                )
                try:
                    pieces.append(
                        ttnn.experimental.deepseek_prefill.post_combine_reduce(
                            out_rm,
                            w_s,
                            idx_s,
                            self.dispatch_table,
                            expert_dim=1,
                            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            combine_row_index=pos_s,
                            skip_row=consts["spare"],
                        )
                    )
                finally:
                    os.environ["URX_FUSE_RS"] = "0"
                continue
            if out is not None and same_dtype and reduce_block is None and pcr_out():
                combine_reduce(
                    out_rm,
                    w_s,
                    idx_s,
                    self.dispatch_table,
                    expert_dim=1,
                    combine_row_index=pos_s,
                    skip_row=consts["spare"],
                    output_tensor=ttnn.narrow(out, 2, out_start + s, e - s),
                )
                for t, owned in block:
                    if owned:
                        ttnn.deallocate(t)
                continue
            part = combine_reduce(
                out_rm,
                w_s,
                idx_s,
                self.dispatch_table,
                expert_dim=1,
                output_memory_config=part_mem,
                combine_row_index=pos_s,
                skip_row=consts["spare"],
            )  # [Cs, H]
            part = ttnn.reshape(part, (1, 1, e - s, H))
            for t, owned in block:
                if owned:
                    ttnn.deallocate(t)
            if reduce_block is not None:
                pieces.append(reduce_block(part, e - s))
                ttnn.deallocate(part)
                continue
            if out is not None:
                # Cast straight into this block's rows of the preallocated output (a narrow view): no concat.
                ttnn.typecast(part, self.out_dtype, output_tensor=ttnn.narrow(out, 2, out_start + s, e - s))
            else:
                pieces.append(
                    part if same_dtype else ttnn.typecast(part, self.out_dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                )
            if not (out is None and same_dtype):
                ttnn.deallocate(part)
        ttnn.deallocate(out_rm)
        ttnn.deallocate(pos_tm)
        ttnn.deallocate(w_rm)
        ttnn.deallocate(idx_rm)
        _om(self.mesh_device, "combine")
        return pieces

    def _reduce_by_chunk(self, x, topk_indices, topk_weights, C, user_len, axis, links, scatter):
        """Batched prefill in TP mode over more than one chunk, each chunk holding whole users: reduce each chunk's
        bf16 output as soon as it is produced and concatenate the reduced rows. per_user_reduce works per user, so
        every user's rows are reduced exactly as in the single-reduce path, but the chunk outputs are not copied into
        one [S, H] buffer first (a bf16 -> bf16 typecast of every chunk, 0.46 ms per 16K-token chunk); the concat
        moves only the reduced rows (1/N of them with scatter)."""
        seq_len = x.shape[-2]
        # Combine blocks of whole users that fit L1 (TP_COMBINE_L1_BYTES): the reduce then reads its input from L1, and
        # the combine output never goes to DRAM.
        users = self._combine_block_users(C, user_len)
        reduced = []
        for start in range(0, seq_len, C):
            n = min(C, seq_len - start)
            chunk = [
                _row_view(x, 2, start, n),
                _row_view(topk_indices, 0, start, n),
                _row_view(topk_weights, 0, start, n),
            ]
            reduced += self._chunk(
                *(t for t, _ in chunk),
                block_tokens=users * user_len,
                reduce_block=lambda b, rows: per_user_reduce(b, rows // user_len, axis, links, scatter=scatter),
            )
            for t, owned in chunk:
                if owned:
                    ttnn.deallocate(t)
        out = ttnn.concat(reduced, dim=2)
        for t in reduced:
            ttnn.deallocate(t)
        return out

    def _combine_block_users(self, C, user_len):
        """Whole users per combine block of the batched TP prefill: as many as fit TP_COMBINE_L1_BYTES (at least 1)."""
        return max(1, min(C // user_len, TP_COMBINE_L1_BYTES // (user_len * self.hidden_size * 2)))

    def _combine_block(self, C):
        """Tokens per combine block. The blocks keep the bf16 combine output in L1 so that only its cast to the bf8
        output is written to DRAM; with a bf16 output (tensor-parallel experts) there is no cast, so the whole chunk
        is one block, written straight to DRAM as the output (no [S, H] copy per layer; 8K TTFT 233.5 -> 231.2 ms)."""
        return C if self.out_dtype == ttnn.bfloat16 else min(C, ROUTED_COMBINE_BLOCK)

    def __call__(self, hidden_states, topk_indices, topk_weights, scatter=False, batch_size=1):
        """hidden_states: [1, 1, S, H] replicated; topk_indices / topk_weights: [S, k] (router top-k path).
        topk_indices are slot ids: id v is expert self.expert_order[v] (the HF id itself when expert_order is None),
        as the MLP's routed router emits them (TopKRouter.with_expert_order).

        Returns the MoE output [1, 1, S, H] (self.out_dtype), all-reduced over the mesh row like the dense TP path; with scatter
        (sequence-parallel prefill, S % (32 * N) == 0) only the reduce-scatter half: [1, 1, S / N, H], device d holding
        rows d * S / N onward, bit-identical to those rows of the all-reduce.

        batch_size > 1 (batched prefill): the S rows are B users' tokens stacked by user; the experts are per token,
        and the reduction is batched_prefill.per_user_reduce (each user's rows as in that user's batch-1 call; with
        scatter, device d holds rows d * S / (B N) onward of every user)."""
        seq_len = hidden_states.shape[-2]
        assert self.supports(
            hidden_states.shape
        ), f"routed prefill needs batch 1, S >= {self.min_seq} and S % 64 == 0, got shape {hidden_states.shape}"
        x = hidden_states
        if len(x.shape) != 4:
            x = ttnn.reshape(x, (1, 1, seq_len, self.hidden_size))
        C = min(self.chunk_size, seq_len)
        axis = self.mesh_config.tp_axis
        links = batched_reduce_links(self.ccl_manager, axis)  # 2 on BH 1x4, batch 1 too (bit-exact vs 1 link)
        user_len = seq_len // batch_size
        # Batched TP prefill whose combine output does not fit L1 in one block (more than one chunk, or one chunk of
        # more users than TP_COMBINE_L1_BYTES holds: b32 1K is one 32K chunk of 4 blocks): combine and reduce block by
        # block, the combine output in L1, instead of one [S, H] DRAM combine output for the reduce to read back.
        if (
            batch_size > 1
            and self.out_dtype == ttnn.bfloat16
            and C % user_len == 0
            and (seq_len > C or self._combine_block_users(C, user_len) * user_len < seq_len)
        ):
            return self._reduce_by_chunk(x, topk_indices, topk_weights, C, user_len, axis, links, scatter)
        Cs = self._combine_block(C)
        # (DFLASH_PF_NOPAD) the rows of each chunk to run: up to the real length rounded up to NOPAD_GRID (a grid that
        # keeps a chunk of >= 4096 tokens at >= 4096, so the op's group layout and K blocks, hence every real row's
        # sums, are those of the padded run); the rest of the output stays zero.
        from ..attention import prefill as _apf_

        np_end = _apf_.nopad_rows(seq_len, 64) if batch_size == 1 else seq_len
        out = None
        if np_end < seq_len:
            out = ttnn.zeros(
                (1, 1, seq_len, self.hidden_size),
                dtype=self.out_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            starts = (c + b for c in range(0, np_end, C) for b in range(0, min(C, np_end - c), Cs))
            if not all(_narrowable(out, 2, r) for r in starts):
                ttnn.deallocate(out)
                out = None
                np_end = seq_len
        _fmin = fuse_rs_min()
        if (
            _fmin
            and seq_len >= _fmin
            and scatter
            and batch_size == 1
            and out is None
            and np_end == seq_len
            and seq_len <= C
            and seq_len <= Cs
            and self.out_dtype == ttnn.bfloat16
        ):
            return self._chunk(x, topk_indices, topk_weights, fuse_rs=(axis, links))[0]
        if out is None and seq_len > Cs:
            out = ttnn.empty(
                (1, 1, seq_len, self.hidden_size),
                dtype=self.out_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            starts = (c + b for c in range(0, seq_len, C) for b in range(0, min(C, seq_len - c), Cs))
            if not all(_narrowable(out, 2, r) for r in starts):
                ttnn.deallocate(out)
                out = None
        outputs = []
        for start in range(0, np_end, C):
            end = min(start + C, np_end)
            if start == 0 and end == seq_len:
                chunk = [(x, False), (topk_indices, False), (topk_weights, False)]
            else:
                # Zero-copy row views where the chunk starts on DRAM bank 0 (any multiple of 256 tokens), else copies.
                chunk = [
                    _row_view(x, 2, start, end - start),
                    _row_view(topk_indices, 0, start, end - start),
                    _row_view(topk_weights, 0, start, end - start),
                ]
            outputs.extend(self._chunk(*(t for t, _ in chunk), out=out, out_start=start))
            for t, owned in chunk:
                if owned:
                    ttnn.deallocate(t)
        if out is None and len(outputs) == 1:
            out = outputs[0]
        elif out is None:
            out = ttnn.concat(outputs, dim=2)
            for t in outputs:
                ttnn.deallocate(t)
        if batch_size > 1:
            reduced = per_user_reduce(out, batch_size, axis, links, scatter=scatter)
            ttnn.deallocate(out)
            return reduced
        if scatter:
            # (DRAM out: the combine output may be in L1, and the reduced rows become the residual)
            reduced = ring_reduce_scatter(out, self.mesh_config.tp_axis, links, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(out)
            return reduced
        _om(self.mesh_device, None)
        reduced = ttnn.all_reduce(
            out,
            num_links=links,
            topology=_ring_topology(),
            cluster_axis=self.mesh_config.tp_axis,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(out)
        _om(self.mesh_device, "allreduce")
        return ttnn.reshape(reduced, (1, 1, seq_len, self.hidden_size))

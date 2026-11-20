# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Shared attention operations for Gemma4.

Uses HF-style ttnn.experimental.rotary_embedding (not the llama variant).
No Meta-format weight conversion needed. No transformation matrices needed.

Handles:
- Per-head RMSNorm (q_norm, k_norm, v_norm) via reshape trick
- Partial RoPE for global layers (split, rotate, concat)
- K=V tying (fused Q+K+K weight, standard nlp_create_qkv_heads split)
- No bias on any projection
- scaling=1.0 (no 1/sqrt(d_k))
"""

import functools
import os

import torch
from loguru import logger

import ttnn
from models.common.sdpa_precision import sdpa_precision_for
from models.common.utility_functions import is_blackhole
from models.demos.gemma4.custom_ops.grid import compute_grid
from models.demos.gemma4.custom_ops.sdpa_prefill_splitk.op import SdpaPrefillSplitK
from models.demos.gemma4.tt.ccl import ccl_allreduce
from models.demos.gemma4.tt.compute_config import prefill_linear_compute_kernel_config
from models.demos.gemma4.tt.decode_matmul import DecodeLinear
from models.demos.gemma4.tt.dram_sharded import DramShardedLinear
from models.demos.gemma4.tt.mesh_orientation import decode_flag

from .weights import AttentionWeights


# GEMMA4_HEAD_NORM_4D=1: decode per-head RMSNorm straight on the [1, batch, heads, head_dim] head tensor.
# The flatten to [1, 1, batch*heads, head_dim] and back are two ReshapeView programs per tensor (the heads
# dim is padded to a tile, so neither is a view): 6 programs per layer, ~1.7 ms of a batch-32 step.
# rms_norm normalizes the last dim per row either way; measured bit-identical (P150, trace replay:
# q/k/v norms 22-41 us -> 7-13 us each). Prefill shapes keep the flatten.
def _head_norm_4d() -> bool:
    return decode_flag("GEMMA4_HEAD_NORM_4D") == "1"


# Non-chunked prefill SDPA silently returns WRONG results once the Q sequence
# exceeds 32768 (2^15) — generation degrades to garbage. Above this length we
# fall back to chunked SDPA (chunk Q, attend the full K prefix from the paged
# cache). Overridable via env for validation (e.g. force chunking at small seq).
# The hardware cliff itself is fixed at 2^15; env only changes when we *switch*
# to the chunked path (may be lower for testing).
PREFILL_SDPA_HARD_MAX = 32768
# Env may force an *earlier* switch to chunked SDPA for testing; never raise
# above the hardware cliff (non-chunked SDPA is wrong past 2^15).
PREFILL_SDPA_MAX_SEQ = min(
    PREFILL_SDPA_HARD_MAX,
    int(os.environ.get("GEMMA4_PREFILL_SDPA_MAX_SEQ", str(PREFILL_SDPA_HARD_MAX))),
)
# Q chunk size for chunked prefill. Must be <= 32768 and a multiple of the SDPA
# q/k_chunk_size (128) and the page block size. 8192 keeps L1 bounded for the
# global layers' head_dim=512.
PREFILL_CHUNK_SIZE = int(os.environ.get("GEMMA4_PREFILL_CHUNK_SIZE", "8192"))
# Sliding-layer chunked prefill stride. The chunked SDPA op is causal-only (no
# sliding window), and the non-chunked op requires Q.s == K.s, so sliding layers
# are chunked with an OVERLAPPING window: each chunk runs SDPA over a slice of
# (stride + sliding_window) positions and keeps only the last ``stride`` rows.
# slice length = stride + sliding_window must stay < PREFILL_SDPA_HARD_MAX.
# Default 16384 (power-of-two): measured faster than near-cliff 30720 on 31B
# 128k prefill (~62s vs ~73s TTFT) while staying well under the 32768 SDPA cliff.
# Must be a multiple of TILE (32). Override via GEMMA4_PREFILL_SLIDING_CHUNK_SIZE.
PREFILL_SLIDING_CHUNK_SIZE = int(os.environ.get("GEMMA4_PREFILL_SLIDING_CHUNK_SIZE", "16384"))


def prefill_short_lived_memcfg() -> ttnn.MemoryConfig:
    """Memory config for short-lived prefill attention activations (Qwen36 #48861).

    Keep q/k/v head-split, q/k RMSNorm, and concat_heads temps in L1 when enabled.
    Long-lived / CCL inputs (o_proj → allreduce) stay DRAM — callers must
    ``to_memory_config(..., DRAM)`` before o_proj.

    ``GEMMA4_PREFILL_L1_ACT=0|1`` (default 0). Measured OOM on 31B / P150x8 /
    chunk4k 128k with L1=1 (``ccl_prefill_ab.tsv``); leave off for long ISL.
    """
    if os.environ.get("GEMMA4_PREFILL_L1_ACT", "0").lower() in ("1", "true", "yes"):
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


def apply_qkv_projection(hidden_states, weights: AttentionWeights, memory_config=None, prefill=False):
    """Fused QKV matmul (no bias for Gemma4).

    ``memory_config`` lets the packed-verify decode keep the projection output
    resident on L1; ``None`` keeps the op default (DRAM) for existing callers.
    ``prefill`` selects the fp32-accumulation prefill compute config.
    """
    ckc = prefill_linear_compute_kernel_config(hidden_states.device()) if prefill else None
    if isinstance(weights.wqkv, DramShardedLinear):
        return weights.wqkv(hidden_states, compute_kernel_config=ckc, out_memory_config=memory_config, prefill=prefill)
    if isinstance(weights.wqkv, DecodeLinear):
        return weights.wqkv(hidden_states, memory_config=memory_config, compute_kernel_config=ckc, prefill=prefill)
    return ttnn.linear(hidden_states, weights.wqkv, memory_config=memory_config, compute_kernel_config=ckc)


def split_qkv_heads_decode(xqkv_fused, config, is_global: bool, tp: int = 1, kv_replicated: bool = False):
    """
    Split fused QKV into separate head tensors for decode mode.
    When TP > 1, uses local head counts (global / tp).
    When kv_replicated (num_kv_heads < TP), each device has 1 KV head (GQA-assigned).
    """
    num_local_heads = config.num_attention_heads // tp
    num_local_kv_heads = 1 if kv_replicated else config.num_key_value_heads // tp
    # Workaround for Blackhole bug in nlp_create_qkv_heads_decode interleaved
    # reader kernel: with DRAM input the kernel zeros odd-indexed Q rows due
    # to a NoC DRAM-read alignment-match violation (see tt-metal #16667). Move
    # the fused QKV from DRAM to L1 before the split — the L1 path uses a
    # different code path that's not affected. No-op on Wormhole (correctness
    # preserved; small extra L1 copy in exchange for arch-portable behavior).
    if xqkv_fused.memory_config().buffer_type == ttnn.BufferType.DRAM:
        xqkv_fused = ttnn.to_memory_config(xqkv_fused, ttnn.L1_MEMORY_CONFIG)
    return ttnn.experimental.nlp_create_qkv_heads_decode(
        xqkv_fused,
        num_heads=num_local_heads,
        num_kv_heads=num_local_kv_heads,
        memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
    )


def split_qkv_heads_prefill(
    xqkv_fused, config, is_global: bool, tp: int = 1, kv_replicated: bool = False, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """
    Split fused QKV into separate head tensors for prefill mode.
    When TP > 1, uses local head counts (global / tp).
    When kv_replicated (num_kv_heads < TP), each device has 1 KV head (GQA-assigned).

    ``memory_config`` defaults to DRAM (true prefill: seq_len can be thousands of
    tokens and would not fit L1). The packed-verify decode caller overrides it to
    L1 so the split output — and the downstream activation stream — stays
    resident on L1 (the op only emits sharded output for sharded input, so an L1
    interleaved input yields L1 interleaved output).
    """
    num_local_heads = config.num_attention_heads // tp
    num_local_kv_heads = 1 if kv_replicated else config.num_key_value_heads // tp
    return ttnn.experimental.nlp_create_qkv_heads(
        xqkv_fused,
        num_heads=num_local_heads,
        num_kv_heads=num_local_kv_heads,
        transpose_k_heads=False,
        memory_config=memory_config,
    )


@functools.lru_cache(maxsize=None)
def _per_head_norm_config(arch, fp32_accumulate):
    return ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=not fp32_accumulate,
        fp32_dest_acc_en=fp32_accumulate,
        packer_l1_acc=False,
    )


def apply_per_head_norm(tensor, weight, eps, with_scale=True, memory_config=None, fp32_accumulate=False):
    """
    Apply RMSNorm per-head on the head_dim dimension.

    Input: [1, num_heads, S, head_dim] or batched prefill [B, num_heads, S, head_dim]
    Process: reshape to [1, 1, num_heads*S, head_dim] (or B*num_heads*S for batch) -> rms_norm -> reshape back

    ``memory_config`` is forwarded to ``rms_norm``; pass L1 to keep the normed
    activation resident on L1 (packed-verify decode path). ``None`` keeps the
    op's default (follows the input's layout). ``fp32_accumulate`` selects the HiFi4 +
    fp32-accumulation compute config used on the prefill path; decode leaves it off.
    """
    orig_shape = tensor.shape
    head_dim = orig_shape[-1]
    # Decode head tensor [1, batch, heads, head_dim]: normalize in place of the flatten (see _head_norm_4d).
    direct_4d = _head_norm_4d() and len(orig_shape) == 4 and orig_shape[0] == 1 and orig_shape[2] <= ttnn.TILE_SIZE
    if direct_4d:
        flat = tensor
    elif len(orig_shape) == 4 and orig_shape[0] > 1:
        batch, num_heads, seq_len, _ = orig_shape
        flat = ttnn.reshape(tensor, (1, 1, batch * num_heads * seq_len, head_dim))
    else:
        num_heads = orig_shape[1]
        seq_or_batch = orig_shape[2]
        flat = ttnn.reshape(tensor, (1, 1, num_heads * seq_or_batch, head_dim))
    # Prefill matches Hugging Face's FP32 per-head Q/K/V RMSNorm (HiFi4 + fp32 accumulation).
    # Decode uses bf16 accumulation: the fp32 config lowered paged-decode attention PCC below the
    # 0.99 gate on both Wormhole and Blackhole (26B / E2B unit tests, 2026-09-11 onwards).
    compute_kernel_config = _per_head_norm_config(tensor.device().arch(), fp32_accumulate)
    if with_scale and weight is not None:
        normed = ttnn.rms_norm(
            flat,
            weight=weight,
            epsilon=eps,
            memory_config=memory_config,
            compute_kernel_config=compute_kernel_config,
        )
    else:
        normed = ttnn.rms_norm(
            flat,
            epsilon=eps,
            memory_config=memory_config,
            compute_kernel_config=compute_kernel_config,
        )

    if direct_4d:
        return normed
    return ttnn.reshape(normed, orig_shape)


def apply_rope(tensor, cos_cache, sin_cache, token_index=None, memory_config=None):
    """
    Apply HF-style rotary position embedding.

    Uses ttnn.experimental.rotary_embedding (not llama variant).
    No transformation matrix needed. Position slicing is internal.

    Args:
        tensor: [1, heads, S, head_dim] (prefill) or [1, batch, heads, head_dim] (decode)
        cos_cache: [1, 1, max_seq_len, head_dim] - full cos cache
        sin_cache: [1, 1, max_seq_len, head_dim] - full sin cache
        token_index: int or None. If int (decode), slices into cache at that position.
                     If None (prefill), applies to full sequence.
        memory_config: forwarded to the rotary op; the packed-verify decode passes
                     L1 to keep the rotated tensor resident on L1.

    Note: rotary_embedding pads dim 2 to TILE_HEIGHT (32) in decode mode.
    We reshape+slice to restore the original logical shape, following the
    tt_transformers _hf_rope_decode pattern.
    """
    orig_shape = tensor.shape
    result = ttnn.experimental.rotary_embedding(tensor, cos_cache, sin_cache, token_index, memory_config=memory_config)

    # In decode mode (token_index provided), dim 2 gets padded to 32.
    # Reshape to indicate logical vs padded size, then slice back.
    if token_index is not None and result.shape[2] != orig_shape[2]:
        result = ttnn.reshape(
            result,
            (orig_shape[0], orig_shape[1], orig_shape[2], orig_shape[3]),
            (orig_shape[0], orig_shape[1], 32, orig_shape[3]),
        )
        result = result[:, :, : orig_shape[2]]

    return result


def _rotate_half(x):
    """NeoX-style rotate_half: cat(-x[..., d/2:], x[..., :d/2])."""
    hd = x.shape[-1]
    x1 = x[..., : hd // 2]
    x2 = x[..., hd // 2 :]
    return ttnn.concat([ttnn.neg(x2), x1], dim=-1)


def apply_rope_decode_peruser(tensor, cos_b, sin_b, prepared=None):
    """Per-user decode RoPE: ``q*cos + rotate_half(q)*sin``.

    Batched, multi-core, and convention-matched to Gemma4's HF NeoX cos/sin
    caches (verified equivalent to the legacy single-position
    ``ttnn.experimental.rotary_embedding`` at PCC ~0.99999 for both sliding and
    global/partial-rotary layers). Unlike that op (one position via token_index,
    i.e. batch=1) and unlike ``rotary_embedding_hf`` (which mis-rotates Gemma4's
    global head_dim=512 partial-rotary cache, PCC ~0.72), this handles per-user
    positions:     ``tensor`` is ``[1, batch, heads, head_dim]`` (batch in dim1, heads in dim2).
    cos_b/sin_b are ``[1, batch, 1, head_dim]`` (one position per user). binary_ng
    can't broadcast over the heads (Y/height) dim within a tile, so the cos/sin
    are materialized over heads with ttnn.repeat before the same-shape multiply.
    """
    heads = tensor.shape[2]
    if cos_b.shape[2] != heads:
        # ``prepared`` (per step, per layer type) caches the head-repeated cos/sin for the layers of a type.
        rep = prepared.get(("heads", heads)) if prepared is not None else None
        if rep is None:
            cos_b = ttnn.repeat(cos_b, ttnn.Shape([1, 1, heads, 1]))
            sin_b = ttnn.repeat(sin_b, ttnn.Shape([1, 1, heads, 1]))
            if prepared is not None:
                prepared[("heads", heads)] = (cos_b, sin_b)
        else:
            cos_b, sin_b = rep
    return ttnn.add(ttnn.mul(tensor, cos_b), ttnn.mul(_rotate_half(tensor), sin_b))


# Step 3b (A/B 0529 / 0533 on the 31B, 2048 and 8192 tokens): the SDPA parallelises over (head, q-chunk) work units,
# so the 31B's 8 Q heads per chip x 2048 / 256 chunks filled 32 of 64 cores; grid (12,10) + q 128 measured -49 % SDPA
# kernel time at 2K (86.5 -> 44.1 ms per prefill) and -12 % TTFT at 8K, q 64 / q 32 lose again (per-chunk overhead).
# Applied on Blackhole for head_dim <= 256 when the chip holds >= 8 Q heads; GEMMA4_PREFILL_SDPA_WIDE=0 keeps the
# (8,8) / q 256 config, the explicit chunk / grid env vars win. The 12B (4 Q heads per chip) keeps its config until
# its >768-position prefill defect is fixed (inventory 4m).
PREFILL_SDPA_WIDE_MIN_HEADS = 8
PREFILL_SDPA_WIDE_GRID = (12, 10)  # the measured grid on the Galaxy's 13x10 P150s; clamped to the device's grid below
PREFILL_SDPA_WIDE_Q = 128
PREFILL_SDPA_BASE_GRID = (8, 8)  # the fixed configs' grid (head_dim 512: (8, 4)), clamped the same way


def sdpa_device_grid(tensor):
    """``(x, y)`` of the compute grid the SDPA may use on ``tensor``'s device (GEMMA4_TEST_GRID=WxH caps it, the
    forced-grid mechanism of custom_ops/grid.py). The CI Blackhole SKUs (harvested P150 / P300) have fewer columns
    than the Galaxy's 13x10 P150s: a constant (12, 10) threw "num_cores <= compute_with_storage_grid_size" there
    (1aaff4164cc CI), so every grid here derives from the device."""
    g = tensor.device().compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    cap = os.environ.get("GEMMA4_TEST_GRID", "").strip().lower()
    if cap and "x" in cap:
        cx, cy = (int(v) for v in cap.split("x", 1))
        gx, gy = min(gx, cx), min(gy, cy)
    return gx, gy


def _fit(grid, device_grid):
    """``grid`` clamped to ``device_grid`` (None = unknown: assume the 8x8 class, never wider)."""
    if device_grid is None:
        return (min(grid[0], 8), min(grid[1], 8))
    return (max(1, min(grid[0], int(device_grid[0]))), max(1, min(grid[1], int(device_grid[1]))))


# Chips with fewer Q heads (the 12B at TP 4: 4 Q / 2 KV heads per chip) take the op's own defaults (no program
# config, q = k = 32 on its full grid) instead: with our q 256 / k 128 config the 12B's logits collapse beyond ~768
# positions on repetitive prompts (inventory 4m: every chunk config between q 32 and 256 moves the cliff, the op
# defaults hold the top-1 to 4096 tokens and are 30 % faster at 2K, +3.7 % wall at 8K). GEMMA4_PREFILL_SDPA_PROGCFG:
# unset = this rule, "1" = always the fixed configs, "0" = always the op defaults (diagnostics).


def prefill_sdpa_program_config(head_dim, seq_len, sliding_window=None, num_heads=None, device_grid=None, masked=False):
    """Tuned SDPAProgramConfig for the non-chunked prefill path (seq <= 32768).

    The op defaults to ``q_chunk=k_chunk=32`` when ``program_config`` is omitted
    (tenstorrent/tt-metal#51911) — up to ~3.7x slower on Gemma4 prefill shapes.
    Explicit larger chunks cut per-chunk launch + softmax-reduction overhead.

    head_dim=512 (global) layers take q=k=128 chunks (q=256 overflows L1) on the
    device's whole grid on Blackhole ((8,4) elsewhere, or with
    ``GEMMA4_PREFILL_SDPA_WIDE=0``); head_dim<=256 (sliding) layers run the full
    (8,8) grid with larger chunks. When ``sliding_window`` is set, cap
    ``k_chunk`` at ``window//2`` so the K loop does not walk mostly-masked
    chunks (#51911). Chunks are multiples of 32 and clamped to ``seq_len``.
    Overridable via ``GEMMA4_PREFILL_SDPA_QCHUNK`` / ``_KCHUNK`` / ``_GRID``. With ``num_heads`` (q heads on this
    chip) >= 8 on Blackhole the wide (12,10) / q 128 config applies (``GEMMA4_PREFILL_SDPA_WIDE=0`` opts out);
    every grid is clamped to ``device_grid`` (the device's compute grid; unknown = the 8x8 class).
    ``masked`` (an explicit ``attn_mask``: the single-chunk prefill of a prompt with images or video) takes k=64 at
    head_dim=512. With q=k=128 the static CBs end at 1,501,120 B, and a 26B-A4B 4-chip engine can hold an L1 buffer
    from 1,499,776 B (``Statically allocated circular buffers ... clash with L1 buffers``).
    """
    seq_len = max(32, int(seq_len))
    progcfg = os.environ.get("GEMMA4_PREFILL_SDPA_PROGCFG", "")
    if progcfg == "0":
        return None  # the op's own defaults (q = k = 32 on its full grid), no program config at all
    explicit = any(
        os.environ.get(k)
        for k in ("GEMMA4_PREFILL_SDPA_QCHUNK", "GEMMA4_PREFILL_SDPA_KCHUNK", "GEMMA4_PREFILL_SDPA_GRID")
    )
    narrow = (
        progcfg != "1"
        and not explicit
        and head_dim <= 256
        and num_heads
        and int(num_heads) < PREFILL_SDPA_WIDE_MIN_HEADS
        and is_blackhole()
    )
    narrow_mode = decode_flag("GEMMA4_PREFILL_SDPA_NARROW") if (narrow and device_grid is not None) else ""
    if narrow_mode == "qwide":
        # the op defaults' numerics (k = 32, the approximate exp the op takes without a program config, the whole
        # grid) with 128 Q rows per work unit instead of 32: the Q chunk only partitions the rows (each row's
        # online softmax walks the same 32-key chunks), so the output is bitwise the default's
        q_n = max(32, min(128, seq_len)) // 32 * 32
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(*_fit(device_grid, device_grid)),
            q_chunk_size=q_n,
            k_chunk_size=32,
            exp_approx_mode=True,
        )
    if narrow_mode == "wide":
        # opt-in A/B: the whole grid at q = k = 128 (window-capped) for the narrow chips (sliding square 4.32 -> 1.52 ms
        # on a Galaxy chip, 31B TP8 shape); accuracy-gated before any default
        k_cap = 128 if sliding_window is None else min(128, max(32, int(sliding_window) // 2))
        q_n, k_n = (max(32, min(c, seq_len)) // 32 * 32 for c in (128, k_cap))
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(*_fit(device_grid, device_grid)),
            q_chunk_size=q_n,
            k_chunk_size=k_n,
            exp_approx_mode=False,
        )
    if narrow:
        return None  # narrow chips (the 12B): the op defaults
    if head_dim >= 512:
        # The SDPA parallelises over (head, q-chunk) units and each unit walks the whole K on one core, so the grid
        # only distributes work (the result is the same per unit). The (8,4) grid ran a 4-head chip's 4096-token
        # chunk on 32 cores; the whole Blackhole grid, measured 2026-11-10 on a Galaxy chip (12x10; 4 Q / 1 KV heads,
        # bfp8 paged K/V, one 4096-token chunk): 3.3 -> 1.7 ms at position 0, 101 -> 51 ms after a 64K cached prefix,
        # 199 -> 101 ms after 128K, PCC unchanged. k stays 128: the chunked op needs every chunk start on a k-chunk
        # multiple (chunk_start % k_chunk) and served cache hits are 128-aligned (SDPA_CHUNK_ALIGN). A masked call runs
        # the unchunked op and takes k 64 (``masked``).
        wide = is_blackhole() and device_grid is not None and os.environ.get("GEMMA4_PREFILL_SDPA_WIDE", "1") != "0"
        grid = ttnn.CoreCoord(*(_fit(device_grid, device_grid) if wide else _fit((8, 4), device_grid)))
        dq, dk = 128, 128
        if masked:
            dk = 64
    else:
        # head_dim<=256: q=k=512 (~3.5 MB) and even q=k=256 (~1.58 MB) overflow
        # L1 (max 1.57 MB); q=256/k=128 keeps the static CBs in budget while
        # still giving wider Q parallelism than the default.
        grid = ttnn.CoreCoord(*_fit(PREFILL_SDPA_BASE_GRID, device_grid))
        dq, dk = 256, 128
    if (
        head_dim <= 256
        and num_heads
        and int(num_heads) >= PREFILL_SDPA_WIDE_MIN_HEADS
        and is_blackhole()
        and os.environ.get("GEMMA4_PREFILL_SDPA_WIDE", "1") != "0"
    ):
        wide = _fit(PREFILL_SDPA_WIDE_GRID, device_grid)
        if wide[0] * wide[1] > PREFILL_SDPA_BASE_GRID[0] * PREFILL_SDPA_BASE_GRID[1]:  # the grid admits the fill
            grid = ttnn.CoreCoord(*wide)
            dq = PREFILL_SDPA_WIDE_Q
    q_chunk = int(os.environ.get("GEMMA4_PREFILL_SDPA_QCHUNK", dq))
    k_chunk = int(os.environ.get("GEMMA4_PREFILL_SDPA_KCHUNK", dk))
    # GEMMA4_PREFILL_SDPA_GRID=WxH (opt-in): the SDPA parallelises over heads x q-chunks, so the 12B's 4 q heads per
    # chip x 8 q-chunks at 2048 tokens fill only 32 of the (8,8) grid's cores; a wider grid and / or a smaller q
    # chunk give it the whole chip (A/B 0529). GEMMA4_PREFILL_SDPA_EXP_APPROX=1 (opt-in): the approximate exp.
    grid_env = os.environ.get("GEMMA4_PREFILL_SDPA_GRID", "").strip().lower()
    if grid_env and "x" in grid_env:
        gw, gh = (int(v) for v in grid_env.split("x", 1))
        grid = ttnn.CoreCoord(*_fit((gw, gh), device_grid))
    exp_approx = os.environ.get("GEMMA4_PREFILL_SDPA_EXP_APPROX", "0") == "1"
    if sliding_window is not None:
        # Wider k_chunk than the window walks masked tiles and can regress vs
        # the flat-32 default on short windows (#51911).
        k_chunk = min(k_chunk, max(32, int(sliding_window) // 2))
    # Chunk sizes must be a multiple of 32 and not exceed the (padded) seq_len.
    q_chunk = max(32, min(q_chunk, seq_len))
    k_chunk = max(32, min(k_chunk, seq_len))
    q_chunk = (q_chunk // 32) * 32
    k_chunk = (k_chunk // 32) * 32
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid,
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=exp_approx,
    )


SPLITK_ENV = "GEMMA4_PREFILL_SDPA_SPLITK"
SPLITK_MIN_PREFIX_ENV = "GEMMA4_PREFILL_SDPA_SPLITK_MIN_PREFIX"


def _splitk_eligible(q_chunk, k_cache, v_cache, page_table, chunk_start, geometry, program_config):
    """Whether this chunked-prefill call takes ``SdpaPrefillSplitK`` (opt-in ``GEMMA4_PREFILL_SDPA_SPLITK=1``): a
    host chunk start of at least ``GEMMA4_PREFILL_SDPA_SPLITK_MIN_PREFIX`` tokens (default 16384; the measurements are
    in custom_ops/sdpa_prefill_splitk/op.py), a geometry where the split pays on this chip (``SdpaPrefillSplitK.pays``) and a call the op supports
    (``SdpaPrefillSplitK.unsupported_reason``); everything else keeps the stock op."""
    if os.environ.get(SPLITK_ENV, "0") != "1" or program_config is None:
        return False
    if chunk_start < int(os.environ.get(SPLITK_MIN_PREFIX_ENV, "16384")):
        return False
    gx, gy = compute_grid(q_chunk.device())
    if not SdpaPrefillSplitK.pays(int(q_chunk.shape[1]), int(q_chunk.shape[2]), program_config.q_chunk_size, gx * gy):
        return False  # the stock schedule already fills this chip (e.g. 8 heads on a 130-core chip)
    ok = (
        SdpaPrefillSplitK.unsupported_reason(
            q_chunk,
            k_cache,
            v_cache,
            page_table,
            chunk_start,
            num_kv_heads=geometry[0],
            block_size=geometry[1],
            q_chunk_size=program_config.q_chunk_size,
            k_chunk_size=program_config.k_chunk_size,
        )
        is None
    )
    if ok and not getattr(_splitk_eligible, "_logged", False):
        _splitk_eligible._logged = True
        logger.info(
            f"{SPLITK_ENV}: split-K prefill SDPA engaged (chunk start {chunk_start}, {int(q_chunk.shape[2])} rows)"
        )
    return ok


def chunked_prefill_sdpa(
    tt_q,
    k_cache,
    v_cache,
    page_table,
    user_id,
    head_dim,
    scale=1.0,
    base_offset=0,
    num_kv_heads=None,
    mesh_config=None,
    host_offset=None,
):
    """Chunked causal prefill SDPA over a paged KV cache.

    Splits the Q sequence into chunks of ``PREFILL_CHUNK_SIZE`` (<=32768) and runs
    ``chunked_scaled_dot_product_attention`` per chunk against the full paged K/V
    (already filled with this user's prompt). This avoids the non-chunked SDPA's
    32768-token Q correctness cliff. Causal-only (no sliding window): use for
    full-attention layers.

    Args:
        tt_q: [1, num_local_heads, seq_len, head_dim] (TILE layout), RoPE'd.
        k_cache, v_cache: paged caches [max_blocks, num_local_kv_heads, block, head_dim].
        page_table: int32 [batch, num_pages] (row ``user_id`` is this user's blocks).
        user_id: which page_table row maps this user's logical->physical blocks.
        head_dim: layer head_dim (512 for global layers; sizes the SDPA grid).
        base_offset: absolute position (in the full sequence) of ``tt_q``'s first
            row. Non-zero for generator-level multi-chunk prefill: chunk N's Q sits
            at ``N*chunk_size`` and must attend the full prior prefix already in the
            paged cache. Added to each internal Q-chunk offset so the op's causal
            mask covers ``[0, base_offset + local_end)``. Must be a multiple of the
            program's ``q_chunk_size`` (128); generator chunk sizes are >=128 powers
            of two so this holds. Pass a device ``ttnn.Tensor`` [1] int32 for
            traced multi-chunk replay (flexible ``chunk_start_idx_tensor`` path).
        num_kv_heads: this layer's local KV-head count. Only needed when the paged
            cache is HMA-shared with a different-shaped layer (vLLM hybrid kv-cache
            groups): the cache's declared (num_kv_heads, block_size, head_dim) then
            belongs to another layer's view (e.g. sliding head_dim=256) while this
            full-attention layer needs head_dim=512. We pass the effective block_size
            / num_kv_heads geometry override to the op so it reinterprets the shared
            buffer — the same override paged_fill_cache / the decode SDPA already use.
            When the cache matches this layer's own view (Option A / single pool) no
            override is passed and behavior is byte-identical to before.
    """
    seq_len = tt_q.shape[-2]
    nh = tt_q.shape[1]
    # Geometry override: reconcile an HMA-shared paged buffer whose declared shape is
    # another layer's view. eff_bs / num_kv_heads recover this layer's block layout
    # (Q drives head_dim). Only forwarded when they differ from the cache's declared
    # shape, so the non-shared (Option A) path takes the op's legacy branch unchanged.
    paged_cache_geometry = None
    if num_kv_heads is not None:
        eff_bs = effective_block_size(k_cache, head_dim, num_kv_heads)
        cache_block_size = k_cache.padded_shape[2]
        cache_num_kv_heads = k_cache.padded_shape[1]
        if eff_bs != cache_block_size or num_kv_heads != cache_num_kv_heads:
            paged_cache_geometry = ttnn.PagedCacheGeometryOverride(
                block_size=eff_bs,
                num_kv_heads=num_kv_heads,
            )
    # The non-chunked path's program config (grid / chunks per head_dim, the GEMMA4_PREFILL_SDPA_* overrides, the
    # units-fill rule over this chip's heads x the q-chunks of one prefill chunk); chunks clamp to one chunk's rows.
    program_config = prefill_sdpa_program_config(
        head_dim,
        min(int(seq_len), PREFILL_CHUNK_SIZE),
        sliding_window=None,
        num_heads=int(nh),
        device_grid=sdpa_device_grid(tt_q),
    )
    q_chunk_size = program_config.q_chunk_size if program_config is not None else 32
    # HiFi4 + FP32 dest-acc: restore the softmax-reduce precision #47311 removed.
    # Matches the non-chunked prefill SDPA so long-context (>32768) prefill keeps
    # the same accumulation precision as the short-seq path.
    from models.demos.gemma4.tt.compute_config import global_prefill_sdpa_fidelity, sdpa_fp32_dest_acc_en

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        tt_q.device().arch(),
        math_fidelity=global_prefill_sdpa_fidelity(),  # full-attention layers only (see the docstring)
        math_approx_mode=False,
        fp32_dest_acc_en=sdpa_fp32_dest_acc_en(True),
        packer_l1_acc=False,
    )

    # Page table row for this user: [1, num_pages], int32, ROW_MAJOR.
    num_pages = page_table.shape[-1]
    if page_table.shape[0] > 1:
        user_pt = ttnn.slice(page_table, [user_id, 0], [user_id + 1, num_pages])
        owns_user_pt = True
    else:
        user_pt = page_table
        owns_user_pt = False

    # CP prefill: partition this Q chunk's rows across lanes (the paged cache already holds the
    # full chunk per column) and all-gather the outputs; unaligned remnants use the replicated path.
    cp = bool(mesh_config is not None and getattr(mesh_config, "cp_prefill", False))
    cp_lanes = mesh_config.lanes if cp else 1
    if cp and (seq_len % (cp_lanes * q_chunk_size) != 0):
        logger.debug(f"CP prefill fallback: seq_len={seq_len} % (lanes {cp_lanes} * q_chunk {q_chunk_size}) != 0")
        cp = False
    elif cp and not getattr(chunked_prefill_sdpa, "_cp_logged", False):
        chunked_prefill_sdpa._cp_logged = True
        logger.info(f"CP prefill ACTIVE: lanes={cp_lanes} seq_len={seq_len} sp_axis={mesh_config.sp_axis}")
    cp_col_off = None
    if cp:
        seq_local = seq_len // cp_lanes
        q_full = tt_q
        tt_q = ttnn.mesh_partition(tt_q, 2, cluster_axis=mesh_config.sp_axis)
        seq_len = seq_local
        col_host = torch.arange(cp_lanes, dtype=torch.int32) * seq_local  # 1D -> [1] per chip
        cp_col_off = ttnn.from_torch(
            col_host,
            device=q_full.device(),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mesh_config.lane_shard_mapper(q_full.device(), 0),
        )

    # split-K (GEMMA4_PREFILL_SDPA_SPLITK): the layer's own KV geometry (num_kv_heads, block_size) on the cache
    if num_kv_heads is not None:
        splitk_geometry = (int(num_kv_heads), effective_block_size(k_cache, head_dim, num_kv_heads))
    else:
        splitk_geometry = (int(k_cache.padded_shape[1]), int(k_cache.padded_shape[2]))
    outs = []
    start = 0
    while start < seq_len:
        clen = min(PREFILL_CHUNK_SIZE, seq_len - start)
        q_chunk = ttnn.slice(tt_q, [0, 0, start, 0], [1, nh, start + clen, head_dim])
        # chunked SDPA needs the Q chunk length to be a multiple of q_chunk_size;
        # pad the (tile-aligned) tail chunk up and slice the result back.
        pad = (-clen) % q_chunk_size
        if pad:
            q_unpadded = q_chunk
            q_chunk = ttnn.pad(q_unpadded, [(0, 0), (0, 0), (0, pad), (0, 0)], value=0.0)
            q_unpadded.deallocate(True)
        if cp:
            # Per-column start: base_offset (+ intra-loop start) + column origin.
            if isinstance(base_offset, ttnn.Tensor):
                chunk_start_t = ttnn.add(base_offset, cp_col_off)
                if start:
                    chunk_start_t2 = ttnn.add(chunk_start_t, start)
                    chunk_start_t.deallocate(True)
                    chunk_start_t = chunk_start_t2
            else:
                chunk_start_t = ttnn.add(cp_col_off, int(base_offset) + start)
            out_chunk = ttnn.transformer.chunked_scaled_dot_product_attention(
                q_chunk,
                k_cache,
                v_cache,
                user_pt,
                chunk_start_idx_tensor=chunk_start_t,
                scale=scale,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                precision=sdpa_precision_for(compute_kernel_config),
                paged_cache_geometry=paged_cache_geometry,
            )
            chunk_start_t.deallocate(True)
        elif (
            isinstance(base_offset, ttnn.Tensor)
            and host_offset is not None
            and _splitk_eligible(
                q_chunk, k_cache, v_cache, user_pt, int(host_offset) + start, splitk_geometry, program_config
            )
        ):
            # the eager continuation's device start tensor keys the stock program on the chunk length only; the
            # split-K op compiles nothing per position (its starts and K ranges are runtime args), so it takes the
            # host start the caller passes alongside (``host_offset``)
            out_chunk = SdpaPrefillSplitK.op(
                q_chunk,
                k_cache,
                v_cache,
                user_pt,
                int(host_offset) + start,
                num_kv_heads=splitk_geometry[0],
                block_size=splitk_geometry[1],
                scale=scale,
                q_chunk_size=program_config.q_chunk_size,
                k_chunk_size=program_config.k_chunk_size,
                compute_kernel_config=compute_kernel_config,
                exp_approx_mode=bool(getattr(program_config, "exp_approx_mode", False)),
            )
        elif isinstance(base_offset, ttnn.Tensor):
            # Traced multi-chunk: runtime offset from device tensor. Generator
            # chunks are <= PREFILL_CHUNK_SIZE so ``start`` is 0 here.
            if start:
                start_t = ttnn.full(
                    shape=base_offset.shape,
                    fill_value=start,
                    dtype=base_offset.dtype,
                    layout=base_offset.layout,
                    device=base_offset.device(),
                )
                chunk_start_t = ttnn.add(base_offset, start_t)
                start_t.deallocate(True)
            else:
                chunk_start_t = base_offset
            out_chunk = ttnn.transformer.chunked_scaled_dot_product_attention(
                q_chunk,
                k_cache,
                v_cache,
                user_pt,
                chunk_start_idx_tensor=chunk_start_t,
                scale=scale,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                precision=sdpa_precision_for(compute_kernel_config),
                paged_cache_geometry=paged_cache_geometry,
            )
            if start:
                chunk_start_t.deallocate(True)
        elif _splitk_eligible(
            q_chunk, k_cache, v_cache, user_pt, int(base_offset) + start, splitk_geometry, program_config
        ):
            # GEMMA4_PREFILL_SDPA_SPLITK: the same attention with each (head, Q chunk)'s K range split over cores
            out_chunk = SdpaPrefillSplitK.op(
                q_chunk,
                k_cache,
                v_cache,
                user_pt,
                int(base_offset) + start,
                num_kv_heads=splitk_geometry[0],
                block_size=splitk_geometry[1],
                scale=scale,
                q_chunk_size=program_config.q_chunk_size,
                k_chunk_size=program_config.k_chunk_size,
                compute_kernel_config=compute_kernel_config,
                exp_approx_mode=bool(getattr(program_config, "exp_approx_mode", False)),
            )
        else:
            out_chunk = ttnn.transformer.chunked_scaled_dot_product_attention(
                q_chunk,
                k_cache,
                v_cache,
                user_pt,
                chunk_start_idx=base_offset + start,
                scale=scale,
                program_config=program_config,
                compute_kernel_config=compute_kernel_config,
                precision=sdpa_precision_for(compute_kernel_config),
                paged_cache_geometry=paged_cache_geometry,
            )
        q_chunk.deallocate(True)
        if pad:
            out_padded = out_chunk
            out_chunk = ttnn.slice(out_padded, [0, 0, 0, 0], [1, nh, clen, head_dim])
            out_padded.deallocate(True)
        outs.append(out_chunk)
        start += clen

    if owns_user_pt:
        user_pt.deallocate(True)

    if cp:
        local = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        if len(outs) > 1:
            for o in outs:
                o.deallocate(True)
        gathered = ttnn.all_gather(local, dim=2, cluster_axis=mesh_config.sp_axis)
        local.deallocate(True)
        cp_col_off.deallocate(True)
        tt_q.deallocate(True)  # the partitioned view created above; q_full stays caller-owned
        return gathered
    if len(outs) == 1:
        return outs[0]
    out = ttnn.concat(outs, dim=2)
    for chunk in outs:
        chunk.deallocate(True)
    return out


def chunked_prefill_sdpa_sliding(tt_q, tt_k, tt_v, sliding_window, head_dim, scale=1.0, *, mm_vision=None, abs_start=0):
    """Chunked causal+sliding-window prefill SDPA for sliding-window layers.

    The chunked SDPA op is causal-only and the non-chunked op requires Q.s==K.s
    (square mask) with the 32768 cliff on that shared length. A sliding-window
    query at position p only depends on K/V in (p - window, p], so we process Q
    in strides of ``PREFILL_SLIDING_CHUNK_SIZE`` and, for each stride, run the
    normal causal+sliding SDPA over an OVERLAPPING slice that also covers the
    preceding ``sliding_window`` positions (Q and K both = that slice, so it's a
    square ≤32768 case). Only the last ``stride`` output rows are kept — their
    full window lies inside the slice; the leading ``window`` rows were already
    emitted by the previous stride.

    Args:
        tt_q, tt_k, tt_v: [1, heads/kv_heads, seq_len, head_dim] (TILE), RoPE'd.
        sliding_window: window size W (Gemma4 sliding layers: 1024, tile-aligned).
        head_dim: layer head_dim (256 for sliding layers).
    Returns:
        [1, num_heads, seq_len, head_dim] attention output (TILE layout).
    """
    seq_len = tt_q.shape[-2]
    nh = tt_q.shape[1]
    nkv = tt_k.shape[1]
    # History must be tile-aligned for ttnn.slice on TILE layout. Gemma4's window
    # (1024) is already a multiple of 32; round up otherwise. Including one extra
    # older key is harmless — sliding_window_size masks it out.
    hist = ((sliding_window + 31) // 32) * 32
    stride = PREFILL_SLIDING_CHUNK_SIZE
    # HiFi4 + FP32 dest-acc: restore the softmax-reduce precision #47311 removed,
    # matching the non-chunked prefill SDPA on the long-context (>32768) path.
    from models.demos.gemma4.tt.compute_config import sdpa_fp32_dest_acc_en, sdpa_math_fidelity

    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        tt_q.device().arch(),
        math_fidelity=sdpa_math_fidelity(ttnn.MathFidelity.HiFi4),
        math_approx_mode=False,
        fp32_dest_acc_en=sdpa_fp32_dest_acc_en(True),
        packer_l1_acc=False,
    )

    # No CP here: this stride-sliced sliding path indexes Q and K/V with the
    # same global positions.
    outs = []
    start = 0
    while start < seq_len:
        out_len = min(stride, seq_len - start)
        slice_start = max(0, start - hist)
        slice_end = start + out_len
        slice_len = slice_end - slice_start
        assert (
            slice_len < PREFILL_SDPA_HARD_MAX
        ), f"sliding SDPA slice_len={slice_len} must stay < {PREFILL_SDPA_HARD_MAX}"
        q_slice = ttnn.slice(tt_q, [0, 0, slice_start, 0], [1, nh, slice_end, head_dim])
        k_slice = ttnn.slice(tt_k, [0, 0, slice_start, 0], [1, nkv, slice_end, head_dim])
        v_slice = ttnn.slice(tt_v, [0, 0, slice_start, 0], [1, nkv, slice_end, head_dim])
        # Explicit program_config (#51911): op default is q/k=32 and ~3x slower
        # on Gemma4 long-seq sliding slices. Cap k_chunk via sliding_window.
        if mm_vision is not None:
            # Vision spans: the slice's causal + window rule and the span overlay as one explicit mask.
            o = ttnn.transformer.scaled_dot_product_attention(
                q_slice,
                k_slice,
                v_slice,
                attn_mask=mm_vision.mask(abs_start + slice_start, slice_len, sliding_window),
                is_causal=False,
                scale=scale,
                program_config=prefill_sdpa_program_config(
                    head_dim, slice_len, sliding_window=None, num_heads=nh, device_grid=sdpa_device_grid(tt_q)
                ),
                compute_kernel_config=compute_kernel_config,
                precision=sdpa_precision_for(compute_kernel_config),
            )
        else:
            o = ttnn.transformer.scaled_dot_product_attention(
                q_slice,
                k_slice,
                v_slice,
                is_causal=True,
                scale=scale,
                sliding_window_size=sliding_window,
                program_config=prefill_sdpa_program_config(
                    head_dim, slice_len, sliding_window=sliding_window, num_heads=nh, device_grid=sdpa_device_grid(tt_q)
                ),
                compute_kernel_config=compute_kernel_config,
                precision=sdpa_precision_for(compute_kernel_config),
            )
        q_slice.deallocate(True)
        k_slice.deallocate(True)
        v_slice.deallocate(True)
        # Keep only the queries [start, slice_end); drop the leading history rows.
        drop = start - slice_start
        if drop:
            o_full = o
            o = ttnn.slice(o_full, [0, 0, drop, 0], [1, nh, slice_end - slice_start, head_dim])
            o_full.deallocate(True)
        outs.append(o)
        start += out_len

    if len(outs) == 1:
        return outs[0]
    out = ttnn.concat(outs, dim=2)
    for chunk in outs:
        chunk.deallocate(True)
    return out


def concat_heads(
    tensor,
    is_decode_mode: bool,
    num_heads: int = None,
    head_dim: int = None,
    mesh_device=None,
    memory_config=None,
    o_proj=None,
):
    """Concatenate attention heads back to hidden dimension.

    Decode uses ``nlp_concat_heads_decode`` (multi-core, width-sharded output)
    instead of ``transpose + nlp_concat_heads``. The decode op needs a
    height-sharded input ([1, batch, heads_padded_to_32, head_dim] sharded with
    one core per user), so the SDPA output (DRAM, [1, batch, heads, head_dim]) is
    resharded first across ``batch`` cores. The old path ran the concat on a
    single core (~30 us/layer) and needed a separate transpose; the decode op
    drops the transpose and spreads work across cores. Output is converted back
    to DRAM interleaved so the downstream o_proj matmul is unchanged.

    Prefill: ``memory_config`` defaults to DRAM; pass L1 for short-lived concat
    temps (caller must DRAM-ify before o_proj / allreduce).
    """
    if is_decode_mode:
        if num_heads is None or head_dim is None:
            raise ValueError("decode concat_heads requires num_heads and head_dim")
        batch = tensor.shape[1]
        if decode_flag("GEMMA4_CONCAT_HEADS_FUSED") == "1" and not tensor.is_sharded():
            # GEMMA4_CONCAT_HEADS_FUSED=1: one program straight from the interleaved SDPA output to the
            # interleaved o_proj input (custom_ops/concat_heads_decode) instead of reshard, concat, reshard, slice.
            # GEMMA4_CONCAT_HEADS_SHARDED=1: the output lands in the DRAM-sharded o_proj matmul's L1 activation
            # layout, so that matmul skips its interleaved -> width-sharded copy (one program fewer per layer).
            from models.demos.gemma4.custom_ops.concat_heads_decode import ConcatHeadsDecode

            out_mem = None
            if (
                decode_flag("GEMMA4_CONCAT_HEADS_SHARDED") == "1"
                and isinstance(o_proj, DramShardedLinear)
                and o_proj.accepts_sharded_rows()
            ):
                out_mem = o_proj.act_memory_config
            return ConcatHeadsDecode.op(tensor, num_heads, out_memory_config=out_mem)
        # One core per user (batch), arranged as a contiguous rectangle. A plain
        # num_cores_to_corerangeset spills into a non-rectangular set once
        # batch > grid width, which the height-sharded mem config rejects
        # ("bad optional access"); num_to_corerange forces a grid-width-aligned
        # rectangle (e.g. batch=8→8x1, 16→8x2, 32→8x4 on an 8-wide grid) that
        # the kernel accepts.
        from models.tt_transformers.tt.model_config import num_to_corerange

        compute_grid = mesh_device.compute_with_storage_grid_size() if mesh_device is not None else None
        physical_grid_x = compute_grid.x if compute_grid is not None else 8
        grid_y = compute_grid.y if compute_grid is not None else 8
        grid_x = min(batch, physical_grid_x)
        if batch >= grid_x and batch % grid_x != 0:
            grid_x = max(x for x in range(grid_x, 0, -1) if batch % x == 0 and batch // x <= grid_y)
        core_grid = ttnn.CoreRangeSet({num_to_corerange(batch, grid_x=grid_x, grid_y=grid_y)})
        shard_cfg = ttnn.create_sharded_memory_config(
            shape=(ttnn.TILE_SIZE, head_dim),
            core_grid=core_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        tensor_sh = ttnn.to_memory_config(tensor, shard_cfg)
        # Output is [1, 1, B(padded to 32), num_heads*head_dim] width-sharded.
        out = ttnn.experimental.nlp_concat_heads_decode(tensor_sh, num_heads=num_heads)
        tensor_sh.deallocate(True)
        out_sh = out
        out = ttnn.sharded_to_interleaved(out_sh, ttnn.DRAM_MEMORY_CONFIG)
        out_sh.deallocate(True)
        # Drop the batch padding (B is padded to 32 by the op) so downstream sees
        # [1, 1, batch, hidden_local] just like the old transpose+concat path.
        if out.shape[2] != batch:
            out_padded = out
            out = out_padded[:, :, :batch, :]
            out_padded.deallocate(True)
        return out
    memory_config = memory_config or ttnn.DRAM_MEMORY_CONFIG
    return ttnn.experimental.nlp_concat_heads(tensor, memory_config=memory_config)


def apply_output_projection(tensor, weights: AttentionWeights, prefill=False, keep_sharded=False, dtype=None):
    """Apply output projection (no bias for Gemma4). ``prefill``: fp32-accumulation config.

    ``keep_sharded`` / ``dtype``: a DRAM-sharded decode o_proj returns its partial sums in the kernel's L1
    width-sharded output layout, in ``dtype``, for the one-shot all-reduce (``ccl.oneshot_matmul_kwargs``); the other
    projections ignore them (their interleaved output takes the composite all-reduce).
    """
    ckc = prefill_linear_compute_kernel_config(tensor.device()) if prefill else None
    if isinstance(weights.o_proj, DramShardedLinear):
        out = weights.o_proj(tensor, compute_kernel_config=ckc, prefill=prefill, keep_sharded=keep_sharded, dtype=dtype)
    elif isinstance(weights.o_proj, DecodeLinear):
        out = weights.o_proj(tensor, compute_kernel_config=ckc, prefill=prefill)
    else:
        out = ttnn.linear(tensor, weights.o_proj, compute_kernel_config=ckc)
    tensor.deallocate(True)
    return out


def apply_allreduce(tensor, mesh_config, ccl_manager, hidden_size: int, slot=None, rows=None):
    """Apply tensor-parallel allreduce if TP > 1.

    Also sufficient under weight_fracture: attention replicates across the other axis.
    ``slot`` / ``rows``: the decode call sites name their one-shot slot ("o") and logical row count (``ccl_allreduce``).
    """
    return ccl_allreduce(tensor, mesh_config, ccl_manager, slot=slot, rows=rows)


def _paged_fill_cache(cache, x, *args, **kwargs):
    """paged_fill_cache requires input dtype == cache dtype; typecast when they differ.

    The temporary cast copy is freed after the fill; the caller still owns ``x``.
    """
    if x.dtype == cache.dtype:
        return ttnn.experimental.paged_fill_cache(cache, x, *args, **kwargs)
    xc = ttnn.typecast(x, cache.dtype)
    try:
        return ttnn.experimental.paged_fill_cache(cache, xc, *args, **kwargs)
    finally:
        try:
            xc.deallocate(True)
        except Exception:
            pass


def effective_block_size(k_cache, head_dim: int, num_kv_heads: int) -> int:
    """Block-size override to pass to paged-cache ops when the cache
    buffer's *allocation* view doesn't match this layer's view.

    vLLM's hybrid kv-cache-groups manager runs a per-block-byte unifier
    and can share one physical buffer between layers of different
    attention types — for Gemma4 that's sliding (head_dim=256, kv=N)
    and full (head_dim=512, kv=M). Per-block elements are preserved
    across HMA-shared views, so a layer recovers its effective
    block_size by inverting the invariant
    ``input_kv * eff_bs * input_hd == cache_kv * cache_bs * cache_hd``:

      eff_bs = cache_kv * cache_bs * cache_hd / (input_kv * input_hd)

    Earlier versions of this helper omitted the ``cache_kv / input_kv``
    factor, which was a no-op for Gemma4-E2B / E4B (sliding and full
    share num_kv_heads) but produced the wrong block_size on
    Gemma4-26B-A4B (kv=8 / 2) and 31B (kv=16 / 4) at small TP, tripping
    the paged_fill_cache / paged_update_cache byte-count check.

    When the cache happens to have been allocated *with* this layer's
    own view, the override is a no-op for the kernel; passing it
    unconditionally keeps the paged_{fill,update}_cache and
    paged_scaled_dot_product_attention_decode call sites symmetric.
    """
    if num_kv_heads <= 0:
        raise ValueError(f"num_kv_heads must be > 0, got {num_kv_heads}")
    if head_dim <= 0:
        raise ValueError(f"head_dim must be > 0, got {head_dim}")

    cache_num_heads = k_cache.padded_shape[1]
    cache_block_size = k_cache.padded_shape[2]
    cache_head_dim = k_cache.padded_shape[-1]

    numerator = cache_num_heads * cache_block_size * cache_head_dim
    denominator = num_kv_heads * head_dim
    if numerator % denominator != 0:
        raise ValueError(
            "KV-cache layout is incompatible with the requested layer view: "
            f"({cache_num_heads} * {cache_block_size} * {cache_head_dim}) is not exactly divisible by "
            f"({num_kv_heads} * {head_dim})"
        )

    return numerator // denominator

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_sfpu_rows``: the GDN recurrence over R rows with the state held in DST and each state column's chain on one
SFPU lane (one program, 48 cores, one (value head, 32-column state block) item per core).

State layout (``to_sfpu_layout``): slice (head h, block b) is 4096 fp32 words, word ``64 (i // 2) + 16 (c // 8) +
2 (c % 8) + i % 2`` holding ``S[h, i, 32 b + c]``, so that unpacked into four DST tiles key row ``i`` is SFPU vector
``i``; a [rows, 1024] fp32 ROW_MAJOR tensor, slice (h, b) at rows ``4 (4 h + b) .. + 4`` (16 KB contiguous). Per row r:
``S = S * decay; v_read = k S; d = (v - v_read) * beta; S = S + k^T d; o = (q S) * 128^-0.5`` with k / q the row's
bf16 key / query (the caller's normalised values) as scalars. The outputs are o (fp32, rows >= R zero) and the state
after the R rows; tier 2 against the FPU recurrence (fp32 lane chains instead of tile matmuls).
"""

from __future__ import annotations

import torch

import ttnn

from .. import program as fp

NAME = "gdn_sfpu_rows"
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
COMPUTE = fp.kernel_source(NAME, "compute.cpp")

HEADS, KEY_HEADS, HEAD_DIM, BLOCKS, BLOCK = 12, 4, 128, 4, 32
SLICE_WORDS, SLICE_PAGES, PAGE_WORDS = HEAD_DIM * BLOCK, 4, 1024
STATE_ROWS = HEADS * BLOCKS * SLICE_PAGES  # 192 pages of 1024 fp32 per layer and device
MAX_ROWS = 32
BF16, FP32 = ttnn.bfloat16, ttnn.float32
CB_STATE, CB_VP, CB_K, CB_Q, CB_GATES, CB_VIN, CB_KQ, CB_STATE_OUT, CB_OP, CB_OSTD = 0, 1, 2, 3, 4, 5, 6, 16, 17, 18
KQ_ROW_BYTES = 1024  # the unpack thread's SFPLOADI words per row (variants 1, 2)
VARIANTS = (0, 1, 2, 3, 4)  # 0 SFPI, 1 raw + replay, 2 + running decay, 3 + macro first loop, 4 + macro update
FP32_COPY_CBS = (CB_STATE, CB_VP)


def slice_order() -> torch.Tensor:
    """[128, 32] int64: the word of (key row i, column c) within a slice."""

    i = torch.arange(HEAD_DIM)[:, None]
    c = torch.arange(BLOCK)[None, :]
    return 64 * (i // 2) + 16 * (c // 8) + 2 * (c % 8) + i % 2


def to_sfpu_layout(state: torch.Tensor) -> torch.Tensor:
    """``[..., 12, 128, 128]`` (S[h, key row, value column]) -> ``[..., 192, 1024]`` fp32 in the slice order."""

    lead = state.shape[:-3]
    blocks = state.reshape(*lead, HEADS, HEAD_DIM, BLOCKS, BLOCK).movedim(-2, -3)  # [..., 12, 4, 128, 32]
    flat = torch.empty(*lead, HEADS, BLOCKS, SLICE_WORDS, dtype=torch.float32)
    flat[..., slice_order().reshape(-1)] = blocks.reshape(*lead, HEADS, BLOCKS, SLICE_WORDS).to(torch.float32)
    return flat.reshape(*lead, STATE_ROWS, PAGE_WORDS)


def from_sfpu_layout(flat: torch.Tensor) -> torch.Tensor:
    """Inverse of ``to_sfpu_layout``."""

    lead = flat.shape[:-2]
    words = flat.reshape(*lead, HEADS, BLOCKS, SLICE_WORDS)[..., slice_order().reshape(-1)]
    return (
        words.reshape(*lead, HEADS, BLOCKS, HEAD_DIM, BLOCK).movedim(-3, -2).reshape(*lead, HEADS, HEAD_DIM, HEAD_DIM)
    )


def reference(state, keys, queries, values, beta, decay, rows: int):
    """float64 reference. ``state`` [12,128,128]; ``keys`` / ``queries`` [rows, 4*128]; ``values`` [rows, 12*128];
    ``beta`` / ``decay`` [rows, 12]. Returns (o [rows, 12*128], state after the rows)."""

    s = state.to(torch.float64).clone()
    out = torch.zeros(rows, HEADS * HEAD_DIM, dtype=torch.float64)
    for r in range(rows):
        for h in range(HEADS):
            kh = h // (HEADS // KEY_HEADS)
            k = keys[r, kh * HEAD_DIM : (kh + 1) * HEAD_DIM].to(torch.float64)
            q = queries[r, kh * HEAD_DIM : (kh + 1) * HEAD_DIM].to(torch.float64)
            v = values[r, h * HEAD_DIM : (h + 1) * HEAD_DIM].to(torch.float64)
            s[h] = s[h] * float(decay[r, h])
            d = (v - k @ s[h]) * float(beta[r, h])
            s[h] = s[h] + torch.outer(k, d)
            out[r, h * HEAD_DIM : (h + 1) * HEAD_DIM] = (q @ s[h]) * HEAD_DIM**-0.5
    return out, s


def gate_tile(beta: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """[1, 1, 32, 64] fp32 (two tiles): beta (row r, head h) at column h, decay at column 16 + h, 1 / decay at
    column 32 + h."""

    tile = torch.zeros(1, 1, 32, 64, dtype=torch.float32)
    rows = beta.shape[0]
    tile[0, 0, :rows, :HEADS] = beta.to(torch.float32)
    tile[0, 0, :rows, 16 : 16 + HEADS] = decay.to(torch.float32)
    tile[0, 0, :rows, 32 : 32 + HEADS] = 1.0 / decay.to(torch.float32)
    return tile


def run(state, keys, queries, values, gates, state_out, out, *, rows: int, variant: int = 2, repeat: int = 1):
    """The program on explicit tensors (local shapes): ``state`` / ``state_out`` [1,1,192,1024] fp32 ROW_MAJOR (slice
    order); ``keys`` / ``queries`` [1,1,32,512] bf16 TILE (row r = row r's normalised key / query per key head);
    ``values`` [1,1,32,1536] bf16 TILE; ``gates`` [1,1,32,64] fp32 TILE (``gate_tile``); ``out`` [1,1,32,1536] fp32
    TILE (rows >= ``rows`` zero). ``variant`` picks the SFPU loop form (``VARIANTS``); ``repeat`` > 1 reruns each
    row's SFPU work (timing only, the outputs are then not the recurrence's)."""

    rows, variant, repeat = int(rows), int(variant), int(repeat)
    if variant not in VARIANTS or repeat < 1:
        raise ValueError(f"{NAME} variant must be one of {VARIANTS} and repeat >= 1, got {variant}, {repeat}")
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"{NAME} rows must be 1..{MAX_ROWS}, got {rows}")
    mesh = state.device()
    items = [(head, block) for head in range(HEADS) for block in range(BLOCKS)]
    work = fp.split_work(len(items), mesh)
    if any(w.count != 1 for w in work):
        raise RuntimeError(f"{NAME} places one item per core; {len(items)} items got {len(work)} cores")
    cores = fp.core_rectangle(work, mesh)
    reader_cta = [rows]
    for tensor in (state, keys, queries, values, gates):
        reader_cta.extend(fp.accessor_args(tensor))
    writer_cta = [rows, *fp.accessor_args(state_out), *fp.accessor_args(out)]
    addrs = [t.buffer_address() for t in (state, keys, queries, values, gates)]
    reader = fp.reader_kernel(READER, cores, reader_cta, [(w.core, [*addrs, *items[w.start]]) for w in work])
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [state_out.buffer_address(), out.buffer_address(), *items[w.start]]) for w in work],
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [rows, variant, repeat],
        [(w.core, [items[w.start][0]]) for w in work],
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        dst_full_sync=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    cbs = [
        fp.cb_descriptor(CB_STATE, FP32, fp.TILE_BYTES[FP32], SLICE_PAGES, cores),
        fp.cb_descriptor(CB_VP, FP32, fp.TILE_BYTES[FP32], 1, cores),
        fp.cb_descriptor(CB_K, BF16, fp.TILE_BYTES[BF16], 4, cores),
        fp.cb_descriptor(CB_Q, BF16, fp.TILE_BYTES[BF16], 4, cores),
        fp.cb_descriptor(CB_GATES, FP32, fp.TILE_BYTES[FP32], 2, cores),
        fp.cb_descriptor(CB_KQ, FP32, KQ_ROW_BYTES, rows + 1, cores),  # + 1: the loops' one-pair prefetch overrun
        fp.cb_descriptor(CB_VIN, BF16, fp.TILE_BYTES[BF16], 1, cores),
        fp.cb_descriptor(CB_STATE_OUT, FP32, fp.TILE_BYTES[FP32], SLICE_PAGES, cores),
        fp.cb_descriptor(CB_OP, FP32, fp.TILE_BYTES[FP32], 1, cores),
        fp.cb_descriptor(CB_OSTD, FP32, fp.TILE_BYTES[FP32], 1, cores),
    ]
    io = [state, keys, queries, values, gates, state_out, out]
    meta = fp.program_meta(NAME, "rows", outputs=((state_out, None), (out, None)))
    fp.run_program(io, fp.program_descriptor([reader, writer, compute], cbs), meta=meta)
    return out

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Pool tensors of the raw fp8_e4m3 KV pool (P2 "F1"): create / zero / write rows / read bytes.  b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s3, ``P2_F1_CPU_SPEC_v3.md`` s3.

Why a module of its own: every op that would create, zero or read the pool in one call REFUSES an FP8 tensor today (``ttnn.zeros`` / ``full`` / ``fill`` / ``zeros_like``, single-device ``to_torch``), and the host image of a
1M-row pool (4 B per float32 element) cannot exist.  What the S4S6 window proved on silicon (U1: every byte of a 1,052,672-row pool written and read back exact): ``ttnn.empty(FP8, ROW_MAJOR)`` + one HOST float32 block
(exactly representable values) converted by ``ttnn.from_torch(dtype=FP8_E4M3)`` per ``BLK`` rows + ``ttnn.experimental.slice_write`` into the pool; read back through a mesh composer and ``.view(uint8)``.
Bytes 0x7F / 0xFF are never produced here (zero is 0x00, the ones column 0x38).

``READY`` is False per side until that side's writers exist: a chain that would run bf16 writers into an FP8 pool corrupts it silently, so ``check_ready`` refuses the construction.  ``decode`` is True since P2 M2 (the W1 row writer
``kv_row_writer_q.cpp`` over THE quantizer ``kv_quant.h``: CPU-exhaustive, ttsim-exact, silicon not yet run); ``prefill`` stays False until W2 ``kv_quant_rows`` and the history reader R1 exist (M3).  Tests flip a side explicitly.
The bf16 path of every caller is untouched (bit for bit as before).
"""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq

BLK = 4096  # rows per host block: 4096 x 576 float32 = 9.4 MB
READY = {
    "decode": True,
    "prefill": False,
}  # decode: W1 exists (P2 M2); prefill: the writer + history reader W2 / R1 do not (P2 M3)


def check_ready(layout: kl.KvLayout, what: str = "decode") -> None:
    if layout.fmt != "e4m3" or READY[what]:
        return
    raise NotImplementedError(
        f"{kl.ENV_FMT}=e4m3: the fp8_e4m3 KV pool has no {what} writer yet (W1 kv_quant row writer: P2 M2; W2 kv_quant_rows / R1 kv_gather_rows: M3); a bf16 writer into an FP8 pool would corrupt it silently"
    )


def is_fp8(t) -> bool:
    return t.dtype == ttnn.DataType.FP8_E4M3


def _rm_dram():
    return ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG


def host_block(codes: np.ndarray) -> torch.Tensor:
    """[rows, cols] uint8 e4m3 codes -> the float32 host tensor ``[1, 1, rows, cols]`` whose FP8 conversion is exactly those codes (the values are representable; 0x7F / 0xFF are refused: never a pool byte)."""
    codes = np.asarray(codes, dtype=np.uint8)
    if ((codes & 0x7F) == 0x7F).any():
        raise ValueError("0x7F / 0xFF (the e4m3 NaN codes) must never be written to the pool")
    return torch.from_numpy(kq.dequant_codes(codes).astype(np.float32)).reshape(1, 1, *codes.shape)


def empty(dev, rows: int, cols: int):
    """The pool tensor ``[1, 1, rows, cols]`` FP8 / ROW_MAJOR / DRAM, bytes unspecified (call ``zero_`` or ``create`` for a defined pool)."""
    lay, mem = _rm_dram()
    return ttnn.empty([1, 1, rows, cols], dtype=ttnn.DataType.FP8_E4M3, layout=lay, device=dev, memory_config=mem)


def write_rows(dev, pool, r0: int, codes: np.ndarray) -> None:
    """Write ``codes`` ([n, cols] uint8) over rows ``r0 .. r0 + n`` of the flat FP8 pool ``[1, 1, rows, cols]`` (one host block, one ``slice_write``)."""
    n, cols = codes.shape
    if not (0 <= r0 and r0 + n <= pool.shape[2] and cols == pool.shape[3]):
        raise ValueError(f"rows {r0}..{r0 + n} x {cols} outside the pool {tuple(pool.shape)}")
    lay, mem = _rm_dram()
    blk = ttnn.from_torch(host_block(codes), dtype=ttnn.DataType.FP8_E4M3, layout=lay, device=dev, memory_config=mem)
    try:
        ttnn.experimental.slice_write(blk, pool, [0, 0, r0, 0], [1, 1, r0 + n, cols], [1, 1, 1, 1])
    finally:
        ttnn.deallocate(blk)


def write_row_ids(dev, pool, rows: np.ndarray, codes: np.ndarray) -> None:
    """Rows ``rows[i]`` of the flat pool := ``codes[i]``; consecutive ids go out as one write each (a paged lane's pages are runs of 128)."""
    rows = np.asarray(rows, dtype=np.int64)
    if len(set(rows.tolist())) != len(rows):
        raise ValueError("duplicate destination rows")
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i] != rows[i - 1] + 1:
            write_rows(dev, pool, int(rows[start]), codes[start:i])
            start = i


def zero_(pool) -> str:
    """Zero the FP8 pool tensor ``pool`` in place, ``BLK`` rows at a time from one zero host block (no ``fill`` / ``zeros_like`` / host image of the pool); returns the method.  A tensor with a batch dim is written through its flat view."""
    dev = pool.device()
    shape = tuple(pool.shape)
    flat = (
        pool
        if shape[0] == 1 and shape[1] == 1
        else ttnn.experimental.view(pool, (1, 1, shape[0] * shape[1] * shape[2], shape[3]))
    )
    rows, cols = flat.shape[2], flat.shape[3]
    zeros = np.zeros((min(BLK, rows), cols), np.uint8)
    for r0 in range(0, rows, BLK):
        n = min(BLK, rows - r0)
        write_rows(dev, flat, r0, zeros[:n])
    return "fp8_blocks"


def create(dev, layout: kl.KvLayout, rows: int, zero_rows=()):
    """A fresh pool ``[1, 1, rows, row_cols]``: every row zero except the K-split ones columns = 0x38 (the constant-1 value columns, as the bf16 pool's ``kv0``), then the ``zero_rows`` all-zero (the dummy-key row:
    ones too, F-1).  Streams blocks; nothing of pool size exists on the host."""
    cols = layout.row_cols
    pool = empty(dev, rows, cols)
    base = np.zeros((min(BLK, rows), cols), np.uint8)
    if layout.ksplit:
        base[:, layout.head_dim : layout.k_col] = kl.ONES_BYTE
    for r0 in range(0, rows, BLK):
        write_rows(dev, pool, r0, base[: min(BLK, rows - r0)])
    for z in zero_rows:
        write_rows(dev, pool, int(z), np.zeros((1, cols), np.uint8))
    return pool


def read_bytes(dev, t) -> np.ndarray:
    """The bytes of an FP8 device tensor as uint8 ``[devices * ..., ]`` (single-device ``to_torch`` refuses FP8: concatenated through a mesh composer along dim 0)."""
    host = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))
    return host.view(torch.uint8).numpy()


# ----------------------------------------------------------------------------------------------------------------------- N1 insertion guard (P3)
# one 64-byte page per lane (a DRAM write is whole pages: the decode writer stages 64 bytes, word 0 = the count)
NAN_FLAG_LANES, NAN_FLAG_WORDS = 32, 16


def _flag_host():
    return torch.zeros(1, 1, NAN_FLAG_LANES, NAN_FLAG_WORDS, dtype=torch.int64).to(torch.uint32)


def nan_flag_create(dev):
    """The per-device flag tensor of the e4m3 decode writer (``kv_row_stage(nan_flag=...)``): uint32 ROW_MAJOR ``[1, 1, 32, 16]``, all zero.  One per device, shared by every layer's chain.
    A lane whose row held a NaN input gets its NaN count in word 0 of its page (the byte written is 0x7F, which the device reads as +512.0); nothing but ``nan_flag_reset`` clears it.
    """
    lay, mem = _rm_dram()
    return ttnn.from_torch(_flag_host(), dtype=ttnn.uint32, layout=lay, device=dev, memory_config=mem)


def nan_flag_reset(flag) -> None:
    """Zero the flag tensor in place (the adapter, when a request starts)."""
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(_flag_host(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), flag
    )


def nan_flag_read(dev, flag) -> np.ndarray:
    """The per-lane NaN counts as ``[devices, 32]`` (word 0 of each lane page): non-zero = the request that ran on that lane must not insert its pages into the prefix cache (and is logged)."""
    host = ttnn.to_torch(flag, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))
    words = host.to(torch.int64).numpy() & 0xFFFFFFFF
    return words.reshape(-1, NAN_FLAG_LANES, NAN_FLAG_WORDS)[:, :, 0]

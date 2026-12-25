# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where the intermediates of the text layers live while a call of a few rows runs (TextInputs.few_rows).

The layers were tuned for many rows, whose intermediates only fit DRAM. With a few thousand tokens in flight the same
tensors take a few ten KB per core, so every op can read and write them in L1. TextModel.forward opens the scope; outside
of it `mem` returns DRAM and nothing changes."""

import math
import os
from contextlib import contextmanager

import ttnn

L1_KB = int(os.environ.get("PPLX_FEW_L1_KB", "130"))  # largest per-core share of one intermediate that goes to L1
L1_ROWS = int(os.environ.get("PPLX_FEW_L1_ROWS", "2048"))  # packed rows up to which the GDN and MLP intermediates do
KV_L1 = os.environ.get("PPLX_FEW_KV_L1", "1") == "1"  # q / k / v of the attention layers in L1
COL_MIN_ROWS = int(os.environ.get("PPLX_FEW_COL_MIN_ROWS", "3"))  # tile rows per grid row for the 2D matmuls
NN_MIN_ROWS = int(os.environ.get("PPLX_FEW_NN_MIN_ROWS", "4"))
NR_FMA = os.environ.get("PPLX_FEW_NR_FMA", "1") == "1"  # q / k norm + rope with accumulating multiplies
NR_TABLES = (
    os.environ.get("PPLX_FEW_NR_TABLES", "1") == "1"
)  # q / k norm + rope with one table per row (qk_norm_rope/norm_rope.h)
NR_FID = os.environ.get("PPLX_FEW_NR_FID", "hifi4")  # HiFi2: 0.0001 less mean cosine
QKV_UNFUSED = os.environ.get("PPLX_FEW_QKV_UNFUSED", "0") == "1"  # matmul, then q / k norm + rope at every row count
QKV_1D_L1 = int(
    os.environ.get("PPLX_FEW_QKV_1D_L1", "0")
)  # outputs of the 1D fused qkv kernel in L1: 1 = k, v, 2 = also q
SDPA_K_MULT = int(
    os.environ.get("PPLX_FEW_SDPA_K_MULT", "1")
)  # the attention K / Q chunk in tiles is rounded up to this
SDPA_Q_MULT = int(os.environ.get("PPLX_FEW_SDPA_Q_MULT", "1"))
SDPA_XA = os.environ.get("PPLX_FEW_SDPA_XA", "0") == "1"  # approximate exp in the attention softmax
SDPA_AUTO_MASK = os.environ.get("PPLX_FEW_SDPA_AUTO_MASK", "1") == "1"  # key padding masked by the op, no dense mask
OWN_ATTN = os.environ.get("PPLX_FEW_OWN_ATTN", "1") == "1"  # tt/gqa_attention.py instead of ttnn's SDPA
ATTN_SCORE_HF2 = (
    os.environ.get("PPLX_FEW_ATTN_SCORE_HF2", "0") == "1"
)  # its score / value matmuls at HiFi2 instead of LoFi
ATTN_VALUE_HF2 = os.environ.get("PPLX_FEW_ATTN_VALUE_HF2", "0") == "1"
NORM_SPLIT_ROWS = int(
    os.environ.get("PPLX_FEW_NORM_SPLIT_ROWS", "160")
)  # tile rows up to which add + norm may split rows
NORM_HALVES = int(
    os.environ.get("PPLX_FEW_NORM_HALVES", "1")
)  # add + norm: half a tile row per core when there are two cores per row
NORM_N_KB = int(
    os.environ.get("PPLX_FEW_NORM_N_KB", "48")
)  # normed input of every layer in L1 up to this share per core
GATES_MIN_ROWS = int(os.environ.get("PPLX_FEW_GATES_MIN_ROWS", "1"))  # tile rows per core of the GDN gates
# "qkv": q / k / v projection, "rope": cos and sin of the call
SITES = set(os.environ.get("PPLX_FEW_SITES", "conv,rec,gates,gnorm,proj,mlp,kv,qkv,rope").split(","))

_ROWS = [0]  # packed rows of the running call, 0 outside the scope


@contextmanager
def few_rows(rows: int, on: bool):
    old, _ROWS[0] = _ROWS[0], rows if on else 0
    try:
        yield
    finally:
        _ROWS[0] = old


def active() -> bool:
    return _ROWS[0] > 0


_TB = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


def share(device, shape, dtype) -> float:
    g = device.compute_with_storage_grid_size()
    return math.prod(shape) / 1024 * _TB[dtype] / (g.x * g.y)


def mem(device, shape, dtype, site: str):
    """Memory config of an intermediate of `site`: L1 inside the scope when its per-core share is small, else DRAM."""
    if (
        _ROWS[0]
        and site in SITES
        and (site == "kv" or _ROWS[0] <= L1_ROWS)
        and share(device, shape, dtype) <= L1_KB * 1024
    ):
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG

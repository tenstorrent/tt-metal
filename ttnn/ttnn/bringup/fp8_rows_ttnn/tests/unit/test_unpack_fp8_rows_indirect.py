# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.unpack_fp8_rows_indirect (pone perf-trace Blocker 1): unpack_fp8_rows (whole grid) with src_page0 /
nbands / out_page0 read on the device from the chunk scalar table (uint32 [1, 64]); the compute kernel (TRISC) reads
nbands from the page the reader stages. P's call (tt/index_keys._decode): rows of (slot, layer) batch b of a key slab
[B, 1, R, 192], src_page0 = b R + row_lo, nbands = n / 32, out_page0 = out_row0 / 32 x 4.
- indirect == direct unpack_fp8_rows(whole_grid=True), bit for bit, at several (b, row_lo, nbands, out_row0);
- the table rewritten without a new prepare;
- THE TRACE PROOF: capture, rewrite, replay == eager at the new values;
- latency direct vs indirect: one PONE_KERN_UNPACK {json} line.
KERN_PP_MODE=mock | device; KERN_PP_MESH (1x1 device default, 4x8 mock)."""

import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

import ttnn

_spec = importlib.util.spec_from_file_location(
    "unpack_fp8_rows_base", Path(__file__).parent / "test_unpack_fp8_rows.py"
)
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)

MODE = os.environ.get("KERN_PP_MODE", "device")
MESH = tuple(int(v) for v in os.environ.get("KERN_PP_MESH", "4x8" if MODE == "mock" else "1x1").split("x"))
REPS = int(os.environ.get("PK_REPS", "30"))
WORDS, B, R, M = 64, 3, 1024, 1024
W_LO, W_NB, W_OUT = 0, 1, 2  # table words of this test: row_lo, nbands, out_row0 / 32
_PARAMS = {"trace_region_size": 4 << 20, "l1_small_size": 24576}


class Ind(NamedTuple):  # (the indirect-value protocol: deepseek_v41_flash_d_p tt/indirect.Ind has the same fields)
    spec: int
    mul: int = 1
    add: int = 0


def ind(word, shift=0, mul=1, add=0):
    return Ind(word | (shift << 16), mul, add)


def _rep(mesh):
    return ttnn.ReplicateTensorToMesh(mesh)


def _u32(mesh, words, device=True):
    kw = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) if device else {}
    return ttnn.from_torch(
        torch.tensor([words], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=_rep(mesh),
        **kw,
    )


def _write(mesh, table, lo, nb, out_row0):
    w = [0] * WORDS
    w[W_LO], w[W_NB], w[W_OUT] = lo, nb, out_row0 // 32
    ttnn.copy_host_to_device_tensor(_u32(mesh, w, device=False), table)


@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [MESH], indirect=True)
def test_unpack_fp8_rows_indirect(mesh_device):
    mesh = mesh_device
    chips = mesh.get_num_devices()
    rows = U._encode(U._keys(chips, B, R, seed=21))
    dev = U._rows_dev(mesh, rows, ttnn.DRAM_MEMORY_CONFIG)
    grid = U._grid(mesh)
    out_d = U._out_dev(mesh, chips, M, torch.full((chips, M, 128), 3.0))
    out_i = U._out_dev(mesh, chips, M, torch.full((chips, M, 128), 3.0))
    table = _u32(mesh, [0] * WORDS)

    def direct(b, lo, nb, o):
        ttnn.bringup.unpack_fp8_rows(
            dev, out_d, row_lo=lo, row_hi=lo + 32 * nb, batch=b, out_row0=o, max_grid=grid, whole_grid=True
        )

    def indirect(b):  # (src_page0 = b R + row_lo: the batch offset a per-site constant; out_page0 = out_row0 / 32 x 4)
        ttnn.bringup.unpack_fp8_rows_indirect(
            dev,
            out_i,
            table,
            src_page0=ind(W_LO, add=b * R),
            nbands=ind(W_NB),
            out_page0=ind(W_OUT, mul=4),
            max_grid=grid,
        )

    for b, lo, nb, o in ((0, 0, 4, 0), (2, 96, 3, 256), (1, 256, 20, 64), (2, 0, 1, 992)):
        _write(mesh, table, lo, nb, o)
        direct(b, lo, nb, o)
        indirect(b)
        if MODE != "mock":
            assert torch.equal(U._host(out_d, chips, M), U._host(out_i, chips, M)), (b, lo, nb, o)
    rec = {"mode": MODE, "mesh": list(MESH)}
    if MODE != "mock":
        b = 1
        _write(mesh, table, 64, 2, 128)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        indirect(b)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        for lo, nb, o in ((128, 5, 512), (0, 12, 0), (960, 2, 32)):
            _write(mesh, table, lo, nb, o)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            direct(b, lo, nb, o)
            assert torch.equal(U._host(out_d, chips, M), U._host(out_i, chips, M)), ("replay", lo, nb, o)
        ttnn.release_trace(mesh, tid)
        rec["trace_replays_equal"] = 3

    def timed(fn):
        for _ in range(3):
            fn()
        ttnn.synchronize_device(mesh)
        ts = []
        for _ in range(REPS):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            fn()
            ttnn.synchronize_device(mesh)
            ts.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn()
        ttnn.synchronize_device(mesh)
        return round(statistics.median(ts), 4), round((time.perf_counter() - t0) * 1e3 / REPS, 4)

    b, lo, nb, o = 1, 0, 20, 0  # (P's keys at chunk 5120, ratio 4: 1280 rows = 40 bands; 20 here)
    _write(mesh, table, lo, nb, o)
    rec["direct_sync_ms"], rec["direct_pipe_ms"] = timed(lambda: direct(b, lo, nb, o))
    rec["ind_sync_ms"], rec["ind_pipe_ms"] = timed(lambda: indirect(b))
    rec["bands"] = nb
    print("PONE_KERN_UNPACK " + json.dumps(rec), flush=True)

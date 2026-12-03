# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace Blocker 1, op 4: tt/page_copy.IdsReorder.ind (iu, cs, valid from the chunk scalar table) vs
IdsReorder.__call__ (the same values as runtime args), on a 1x1 mesh (SP = 1: no gather; the kernel's start-class and
pad logic is what the values drive). The engine ids random (some past the vocabulary: clamped), starts across the
W-units, valid both full and partial.
- indirect == direct, bit for bit;
- THE TRACE PROOF: capture ind() into a persistent output, rewrite (iu, cs, valid), replay == eager direct;
- latency direct vs indirect: one PONE_KERN_IDS {json} line.
KERN_PP_MODE=mock (build + enqueue only) | device."""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.deepseek_v41_flash_d_p.tt import indirect as IND
from models.demos.deepseek_v41_flash_d_p.tt import page_copy as PC

MODE = os.environ.get("KERN_PP_MODE", "device")
REPS = int(os.environ.get("PK_REPS", "50"))
WORDS, CHUNK, VOCAB = 64, 1024, 129280
W_IU, W_CS, W_VALID = 0, 1, 2
_PARAMS = {"trace_region_size": 4 << 20}


def _rep(mesh):
    return ttnn.ReplicateTensorToMesh(mesh)


def _u32(mesh, t, device=True):
    kw = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) if device else {}
    return ttnn.from_torch(
        t.to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=_rep(mesh), **kw
    )


def _write(mesh, table, w, start, valid):
    words = [0] * WORDS
    words[W_IU], words[W_CS], words[W_VALID] = (start % w) // 32, 0, max(0, min(valid, CHUNK))
    ttnn.copy_host_to_device_tensor(_u32(mesh, torch.tensor([words], dtype=torch.int64), device=False), table)


@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_ids_reorder_indirect(mesh_device):
    mesh = mesh_device
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, VOCAB + 500, (1, 1, CHUNK), generator=g, dtype=torch.int64)
    inp = _u32(mesh, ids)
    table = _u32(mesh, torch.zeros(1, WORDS, dtype=torch.int64))
    IND.set_table(mesh, table)
    ir = PC.IdsReorder(mesh, CHUNK, VOCAB)
    w = ir.w
    out_i = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    ind_args = (IND.Ind(W_IU), IND.Ind(W_CS), IND.Ind(W_VALID))
    for start, valid in ((0, CHUNK), (5 * 32 + 3, CHUNK), (31 * 32, 700), (3 * CHUNK + 96, 37), (64, 0)):
        _write(mesh, table, w, start, valid)
        d = ir(inp, start, valid)
        ir.ind(inp, *ind_args, out=out_i)
        if MODE != "mock":
            a, b = ttnn.to_torch(d), ttnn.to_torch(out_i)
            assert torch.equal(a, b), f"start {start} valid {valid}: {int((a != b).sum())} ids differ"
        ttnn.deallocate(d)
    rec = {"mode": MODE, "chunk": CHUNK}
    if MODE != "mock":
        _write(mesh, table, w, 0, CHUNK)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        ir.ind(inp, *ind_args, out=out_i)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        for start, valid in ((7 * 32, CHUNK), (13 * 32 + 1, 513), (0, 1)):
            _write(mesh, table, w, start, valid)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            d = ir(inp, start, valid)
            assert torch.equal(ttnn.to_torch(d), ttnn.to_torch(out_i)), f"replay at start {start} valid {valid}"
            ttnn.deallocate(d)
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

    _write(mesh, table, w, 96, CHUNK)
    out_d = []

    def direct():
        out_d.append(ir(inp, 96, CHUNK))
        if len(out_d) > 4:
            ttnn.deallocate(out_d.pop(0))

    rec["direct_sync_ms"], rec["direct_pipe_ms"] = timed(direct)
    rec["ind_sync_ms"], rec["ind_pipe_ms"] = timed(lambda: ir.ind(inp, *ind_args, out=out_i))
    print("PONE_KERN_IDS " + json.dumps(rec), flush=True)

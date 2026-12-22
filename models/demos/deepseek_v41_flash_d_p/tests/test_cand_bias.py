# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""rf-pstep2 DSV41_RFP2_IDX_BIAS: tt/cand_bias.CandBias against the stock bias (ttnn.scatter of zeros into the -inf row tensor +
to_layout TILE), bit for bit, on one chip (a 1 x 1 mesh): several capacities (CB_NBS, blocks; the served 1M capacity is 130560),
random candidate ids (duplicates, block 0 and the last block, rows with every id the same), several calls into the same persistent
bias (no state between calls); then us a call of both (wall of CB_RUNS synced calls).

    CB_NBS=512,4096,130560 pytest models/demos/deepseek_v41_flash_d_p/tests/test_cand_bias.py -s
"""

from __future__ import annotations

import os
import time

import pytest
import torch

import ttnn

SQ, K = 160, 2048
NBS = [int(x) for x in os.environ.get("CB_NBS", "512,4096,130560").split(",")]
RUNS = int(os.environ.get("CB_RUNS", "20"))


@pytest.fixture(scope="module")
def mesh():
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield m
    ttnn.close_mesh_device(m)


def _cands(g, nb, kind):
    if kind == "uniform":
        return torch.randint(0, nb, (SQ, K), generator=g)
    if kind == "low":  # (a short context: every id in the first blocks, many duplicates)
        return torch.randint(0, min(nb, 363), (SQ, K), generator=g)
    if kind == "edges":
        c = torch.randint(0, nb, (SQ, K), generator=g)
        c[:, 0], c[:, 1], c[5, :] = 0, nb - 1, nb // 2
        return c
    raise ValueError(kind)


def _up(mesh, t, dtype, layout):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("nb", NBS)
def test_cand_bias(mesh, nb):
    from models.demos.deepseek_v41_flash_d_p.tt.cand_bias import CandBias, reference

    g = torch.Generator().manual_seed(nb)
    neg = _up(mesh, torch.full((1, 1, SQ, nb), float("-inf")), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    src = _up(mesh, torch.zeros(1, 1, SQ, K), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    cb = CandBias(mesh, SQ, nb, K)
    for kind in ("uniform", "low", "edges", "uniform", "low"):
        c = _cands(g, nb, kind).to(torch.int32).reshape(1, 1, SQ, K)
        cands = _up(mesh, c, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        ref = reference(neg, cands, src)
        got = cb(cands)
        a = ttnn.to_torch(ttnn.get_device_tensors(got)[0]).view(torch.int16)
        b = ttnn.to_torch(ttnn.get_device_tensors(ref)[0]).view(torch.int16)
        # (definition, host: 0 at every candidate block, -inf elsewhere)
        want = torch.full((SQ, nb), float("-inf"))
        want.scatter_(1, c.reshape(SQ, K).long(), 0.0)
        d = want.to(torch.bfloat16).view(torch.int16)
        same_ref = torch.equal(a, b)
        same_def = torch.equal(a.reshape(SQ, nb), d)
        print(f"CB nb {nb} {kind}: equal to stock {same_ref}, to the definition {same_def}", flush=True)
        assert same_ref and same_def, (nb, kind, int((a != b).sum()))
        ttnn.deallocate(ref)
        ttnn.deallocate(cands)
    for kind, side in [(k, s) for k in ("uniform", "low") for s in ("stock", "cb", "stock", "cb")]:
        cands = _up(mesh, _cands(g, nb, kind).to(torch.int32).reshape(1, 1, SQ, K), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(RUNS):
            if side == "cb":
                cb(cands)
            else:
                ttnn.deallocate(reference(neg, cands, src))
        ttnn.synchronize_device(mesh)
        print(
            f"CB timing nb {nb} {kind} {side}: {1e6 * (time.perf_counter() - t0) / RUNS:.1f} us a call (wall, synced)",
            flush=True,
        )
        ttnn.deallocate(cands)

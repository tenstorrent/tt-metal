# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a67 (stage 4): ring2's routing index (scan + gather) and combine at the full preview size (3 local heads, 115,712
rows of the ring, top-6 of 256 experts, Zipf-skewed synthetic routing), isolated: the a58 kernels vs the a67 fast
per-pair loops (ring2.FAST), outputs compared bitwise on three devices, host-synchronized loop timings. Also the
combine with its compute's tilize / matmul skipped (diagnostic, CDIAG 2) to see which RISC bounds it, and the
untilize of the gathered x. Writes a67_r2ops.json."""

import json
import os
import time

import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH

HL, D, K, E = 3, 256, 6, 256
N = int(os.environ.get("MAGI2_A67_N", "115712"))
DEVS = (0, 9, 31)


def _routing(gen: torch.Generator) -> torch.Tensor:
    """[1, HL, N, 2K] bf16: per row top-K expert ids (Gumbel top-k on Zipf 1.0 popularity) | weights in (0.1, 1)."""
    out = torch.zeros(1, HL, N, 2 * K)
    for h in range(HL):
        logp = -1.0 * torch.log(torch.randperm(E, generator=gen).float() + 1.0)
        u = torch.rand(N, E, generator=gen).clamp_min(1e-9)
        idx = (logp - torch.log(-torch.log(u))).topk(K, dim=-1).indices
        out[0, h, :, :K] = idx.float()
        out[0, h, :, K:] = 0.1 + 0.9 * torch.rand(N, K, generator=gen)
    return out.bfloat16()


def _dev(t: ttnn.Tensor, i: int) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[i])


@MESH
@pytest.mark.timeout(900)
def test_a67_r2ops(mesh_device):
    from models.tt_dit.models.transformers.magi2 import ring2
    from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout
    from models.tt_dit.parallel.manager import CCLManager

    lay = MeshLayout(mesh_device, CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring), 1, 0)
    reps = int(os.environ.get("MAGI2_A67_REPS", "20"))
    out = {"n": N}
    gen = torch.Generator().manual_seed(7)
    r2_all = ttnn.from_torch(_routing(gen), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip
    dev_info = ring2.device_info(lay)

    def timed(fn, drop):
        y = fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            drop(y)
            y = fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) / reps * 1000, 4), y

    def drop_index(res):
        xri, info, tables = res
        for t in (xri, info, tables[0], tables[1]):
            ttnn.deallocate(t)

    index = lambda: ring2.ring2_index(r2_all, dev_info, K, 8, balance=True)  # noqa: E731
    results = {}
    for fast in (False, True, False, True):
        ring2.FAST["on"] = fast
        ms, res = timed(index, drop_index)
        out.setdefault(f"index_fast{int(fast)}", []).append(ms)
        if fast not in results:
            results[fast] = res
        else:
            drop_index(res)
        logger.info(f"A67 index fast={fast}: {ms} ms")
    # bitwise: info, cnt, ltab whole; x_row_index on each expert's valid entries
    lw = ring2.layout(HL)
    same = []
    for i in DEVS:
        a = [_dev(t, i) for t in (results[False][1], results[False][2][0], results[False][2][1])]
        b = [_dev(t, i) for t in (results[True][1], results[True][2][0], results[True][2][1])]
        ok = all(torch.equal(x, y) for x, y in zip(a, b))
        info = a[0].flatten().to(torch.int64)
        xa, xb = _dev(results[False][0], i).flatten(), _dev(results[True][0], i).flatten()
        for g in range(HL * ring2.SLOTS):
            c = int(info[lw["counts"] + g])
            ok = ok and torch.equal(xa[g * N:g * N + c], xb[g * N:g * N + c])
        same.append(ok)
        if i == 0:
            out["pairs_dev0"] = int(info[lw["cuts"] + 2])
    out["index_bit_identical"] = same
    logger.info(f"A67 index bit-identical {same}, pairs on device 0 {out.get('pairs_dev0')}")
    drop_index(results[True])
    xri, info, tables = results[False]

    # combine: y rows on device (random values)
    y_rows = ring2.y_rows(HL, N, K)
    try:
        y = ttnn.rand([y_rows, D], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                      memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    except Exception as e:  # noqa: BLE001
        out["rand_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        y = ttnn.full([y_rows, D], 0.5, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device,
                      memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    comb = lambda: ring2.ring2_combine(y, r2_all, tables, info, K, K, 8)  # noqa: E731
    outs = {}
    for fast, cdiag in ((False, 0), (True, 0), (False, 0), (True, 0), (False, 2), (True, 2)):
        ring2.FAST["on"], ring2.FAST["cdiag"] = fast, cdiag
        ms, c = timed(comb, ttnn.deallocate)
        out.setdefault(f"combine_fast{int(fast)}_cdiag{cdiag}", []).append(ms)
        logger.info(f"A67 combine fast={fast} cdiag={cdiag}: {ms} ms")
        if cdiag == 0 and fast not in outs:
            outs[fast] = [_dev(c, i) for i in DEVS]
        ttnn.deallocate(c)
    ring2.FAST["cdiag"] = 0
    out["combine_bit_identical"] = [bool(torch.equal(a, b)) for a, b in zip(outs[False], outs[True])]
    out["combine_finite"] = [bool(torch.isfinite(a.float()).all()) for a in outs[False]]
    logger.info(f"A67 combine bit-identical {out['combine_bit_identical']}")
    ttnn.deallocate(y)
    drop_index(results[False])

    # untilize of the gathered x vs the local rows only
    xt = ttnn.rand([HL * N, D], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                   memory_config=ttnn.DRAM_MEMORY_CONFIG) if "rand_error" not in out else None  # fmt: skip
    if xt is not None:
        ms, u = timed(lambda: ttnn.to_layout(xt, ttnn.ROW_MAJOR_LAYOUT), ttnn.deallocate)
        out["untilize_all"] = ms
        ttnn.deallocate(u)
        xl = ttnn.slice(xt, [0, 0], [HL * N // 8, D])
        ms, u = timed(lambda: ttnn.to_layout(xl, ttnn.ROW_MAJOR_LAYOUT), ttnn.deallocate)
        out["untilize_local"] = ms
        for t in (u, xl, xt):
            ttnn.deallocate(t)
    ring2.FAST["on"] = os.environ.get("MAGI2_R2_FAST", "0") == "1"

    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a67_r2ops.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    logger.info(f"A67 R2OPS {json.dumps(out, default=str)}")
    assert all(same) and all(out["combine_bit_identical"])


@MESH
@pytest.mark.timeout(600)
def test_a67_rm4(mesh_device):
    """a67 rm4: the local rows written row-major into tile pages (ring2.rm4_tiles) and gathered as tiles == the
    gathered tiles untilized (bytes, 4 rows per 2 KB page); timings of rm4 + gather vs gather + untilize."""
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import ring2
    from models.tt_dit.parallel.manager import CCLManager

    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    reps = int(os.environ.get("MAGI2_A67_REPS", "20"))
    sp = tuple(mesh_device.shape)[1]
    gen = torch.Generator().manual_seed(3)
    xt = torch.randn(1, HL, N, D, generator=gen).bfloat16()
    x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape),
                                                           dims=(None, 2)))  # fmt: skip
    out = {}

    def timed(fn):
        y = fn()
        ttnn.synchronize_device(mesh_device)
        t0 = time.time()
        for _ in range(reps):
            ttnn.deallocate(y)
            y = fn()
        ttnn.synchronize_device(mesh_device)
        return round((time.time() - t0) / reps * 1000, 4), y

    def tip():
        g = lm.all_gather(ccl, x, dim=2, mesh_axis=1, use_hyperparams=True)
        u = ttnn.to_layout(ttnn.reshape(g, [HL * N, D]), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(g)
        return u

    def rm4():
        r = ring2.rm4_tiles(x)
        g = lm.all_gather(ccl, r, dim=2, mesh_axis=1, use_hyperparams=True)
        ttnn.deallocate(r)
        return g

    out["rm4_only"], y = timed(lambda: ring2.rm4_tiles(x))
    ttnn.deallocate(y)
    r = ring2.rm4_tiles(x)
    out["ag_of_rm4_only"], y = timed(lambda: lm.all_gather(ccl, r, dim=2, mesh_axis=1, use_hyperparams=True))
    ttnn.deallocate(y)
    ttnn.deallocate(r)
    for _ in range(2):
        ms, a = timed(tip)
        out.setdefault("tip_ag_untilize", []).append(ms)
        ttnn.deallocate(a)
        ms, b = timed(rm4)
        out.setdefault("rm4_ag", []).append(ms)
        ttnn.deallocate(b)
    a, b = tip(), rm4()
    same = []
    for i in (0, 13, 31):
        ra = ttnn.to_torch(ttnn.get_device_tensors(a)[i]).view(torch.int16).flatten()
        rb = ttnn.to_torch(ttnn.get_device_tensors(b)[i])  # [1, HL, 8 N, 32] tiles: pages = row-major rows
        rb = rb.reshape(1, HL, 8 * N // 32, 32, 32)  # (to_torch untilizes: rebuild the page bytes from the tiles)
        # tile -> face-ordered bytes: faces (r // 16, c // 16), rows of 16
        f = rb.reshape(1, HL, -1, 2, 16, 2, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(-1)
        same.append(bool(torch.equal(ra, f.view(torch.int16))))
    out["rm4_bytes_equal"] = same
    out["sp"] = sp
    logger.info(f"A67 RM4 {json.dumps(out)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a67_rm4.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    assert all(same)

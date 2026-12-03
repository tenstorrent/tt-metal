# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.5b: ttnn.bringup.ds41.embedding after its re-sync to main d8954a394ca (#66604: a token that repeats the previous one
reuses the staged row, in the fused TILE reader and the ROW_MAJOR reader; Metal 2 / runtime-rows changes) at this
model's calls on the held mesh. The NC.9 server order (#ifdef SERVER_ORDER in the fused reader) must clamp before
#66604's repeat comparison, in both of its passes.

Mesh only (0 model loads; the resident runner's open mesh). Every case is compared exactly with a torch reference
(an embedding is a row gather: exact), every chip, then repeated 3 times on fresh buffers (bit for bit):
    srv<chunk>_<grid>  tt/page_copy.IdsReorder.embed's call (the SP all-gather's output, [SP, 1, W] uint32 the same on
                       every chip; server_start / server_valid / clamp_max; TILE bf16 out, DRAM), 4 (start, valid)
                       sets incl. a start in the middle of a mesh row and valid < chunk, ids past the vocabulary,
                       runs of repeated ids (#66604's path), on the whole grid (dm_grid outside regions) and 11 x 10.
                       Also the program-cache growth over new values and new ids (gated 0: rule 20) and the host us
                       of a warm call.
    nat<chunk>         tt/model.embed's natural-order call ([1, W] ids a chip, TILE bf16 out, DRAM).
    rm<width>_n<n>     tt/attention.TtWindowCache.write / tt/compressor served rows: the server-order index row
                       ([1, n W] uint32) into the chunk's rows ([chunk, width] bf16 ROW_MAJOR), ROW_MAJOR out.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_emb_resync.py"
"""

from __future__ import annotations

import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh, 0 model loads)
BATCH_LAYERS = "none"
DRAM = ttnn.DRAM_MEMORY_CONFIG
VOCAB = 4096  # (the program does not depend on the row count; ids up to VOCAB + 300 clamp)
DIM_CHIP = 1024  # the model's embedding columns a chip (dim 4096 / TP 4 on the 8x4)
REPEATS = 3


def _ids_with_runs(gen, n: int) -> torch.Tensor:
    """Random ids (some past the vocabulary) with runs of repeated ids, inside and across 32-id units."""
    ids = torch.randint(0, VOCAB + 300, (n,), generator=gen, dtype=torch.int64)
    for lo, ln, v in ((40, 80, 7), (300, 40, VOCAB + 5), (520, 9, 0), (n - 70, 50, 123)):
        ids[lo : lo + ln] = v
    ids[1000 % n : 1000 % n + 6] = VOCAB + 77  # (past the vocabulary: clamped, then a run)
    return ids


def _ref_rows(w_host: torch.Tensor, ids: torch.Tensor, c: int) -> torch.Tensor:
    return w_host[:, c * DIM_CHIP : (c + 1) * DIM_CHIP][ids]


def _chips(t) -> list:
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.int16) if x.dtype == torch.bfloat16 else x


def _diff(got: list, ref: list) -> int:
    m = 0
    for g, r in zip(got, ref):
        g = _bits(g.reshape(r.shape).contiguous()).to(torch.int64)
        m = max(m, int((g - _bits(r.contiguous()).to(torch.int64)).abs().max()))
    return m


def _server(nat: torch.Tensor, start: int, sp: int, w: int) -> torch.Tensor:
    """The engine's ids in the server's row order (serving_contract.md "Input": row (g / W) mod SP, positions
    ascending; tt/attention.WindowGeometry.server_rows): row r holds chunk offsets k W - intra + j (k = (r - c_start)
    mod SP), the start row (k == 0) its head j < W - intra and then the chunk's last intra offsets."""
    s, intra, c_start = sp * w, start % w, (start // w) % sp
    j = torch.arange(w)
    srv = torch.empty(sp, w, dtype=torch.int64)
    for r in range(sp):
        k = (r - c_start) % sp
        d = torch.where(j < w - intra, j, s - w + j) if k == 0 else k * w - intra + j
        srv[r] = nat[d]
    return srv


def _case(mesh, fn, ref: list, cache_args=None) -> dict:
    """fn(v) -> output tensor; ref[v] the per-chip reference list. Exact check of every value set, repeats, growth."""
    worst, rep = 0, 0
    first = []
    for v in range(len(ref)):
        out = fn(v)
        got = _chips(out)
        worst = max(worst, _diff(got, ref[v]))
        first.append(got)
        ttnn.deallocate(out)
    for _ in range(REPEATS):
        for v in range(len(ref)):
            out = fn(v)
            rep = max(rep, _diff(_chips(out), first[v]))
            ttnn.deallocate(out)
    res = dict(mismatch=worst, repeat=rep)
    if cache_args is not None:
        new_fn, n_new = cache_args
        ttnn.synchronize_device(mesh)
        before = mesh.num_program_cache_entries()
        for v in range(n_new):
            ttnn.deallocate(new_fn(v))
        ttnn.synchronize_device(mesh)
        res["growth"] = mesh.num_program_cache_entries() - before
        for _ in range(3):
            ttnn.deallocate(fn(0))
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(40):
            ttnn.deallocate(fn(0))
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh)
        res["host_us"] = round((t1 - t0) / 40 * 1e6, 1)
    return res


@mesh_parametrize(timeout_s=1800)
def test_emb_resync_model_calls(mesh_device):
    mesh = mesh_device
    if mesh is None or mesh.get_num_devices() < 2:
        pytest.skip("device test on a mesh of at least two chips")
    from models.demos.deepseek_v41_flash_d_p.tt.cores import max_grid

    R, C = tuple(mesh.shape)
    gen = torch.Generator().manual_seed(15)
    w_host = (torch.randn(VOCAB, DIM_CHIP * C, generator=gen) * 2).to(torch.bfloat16)
    weight = ttnn.from_torch(
        w_host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(None, 1)),
    )  # fmt: skip
    vmax = VOCAB - 1
    res = {}
    tens = []

    def up(host, mapper, dtype=ttnn.uint32):
        t = ttnn.from_torch(
            host, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=mapper
        )
        tens.append(t)
        return t

    try:
        for chunk in (8192, 5120):
            w = chunk // R
            s = chunk
            sets = [(139264 + 3 * w + 96, s), (51200 + 64, s - 1000), (0, 77), (1024000 + 5 * w + 224, s - 33)]
            new_sets = [(262144 + w + 32, s - 1), (786432 + 7 * w + 32 * 3, s - 500)]

            def srv_inputs(sts):
                ins, refs = [], []
                for start, valid in sts:
                    nat = _ids_with_runs(gen, s)
                    srv = _server(nat, start, R, w)
                    ins.append(
                        (up(srv.reshape(R, 1, w).to(torch.int32), ttnn.ReplicateTensorToMesh(mesh)), start, valid)
                    )
                    eff = nat.clone()
                    eff[valid:] = vmax
                    eff = eff.clamp(max=vmax)
                    refs.append(
                        [
                            _ref_rows(w_host, eff[r * w : (r + 1) * w], c).reshape(1, w, DIM_CHIP)
                            for r in range(R)
                            for c in range(C)
                        ]
                    )
                return ins, refs

            ins, refs = srv_inputs(sets)
            new_ins, _ = srv_inputs(new_sets)
            for gname, grid in (("full", None), ("11x10", max_grid(mesh))):
                kw = dict(layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=DRAM, max_grid=grid)

                def call(v, ins=ins, kw=kw):
                    t, start, valid = ins[v]
                    return ttnn.bringup.ds41.embedding(
                        t, weight, server_start=int(start), server_valid=int(valid), clamp_max=vmax, **kw
                    )

                def call_new(v, new_ins=new_ins, kw=kw):
                    t, start, valid = new_ins[v]
                    return ttnn.bringup.ds41.embedding(
                        t, weight, server_start=int(start), server_valid=int(valid), clamp_max=vmax, **kw
                    )

                res[f"srv{chunk}_{gname}"] = _case(mesh, call, refs, (call_new, len(new_ins)))

            # tt/model.embed's natural-order call: [1, W] ids a chip (mesh row r: positions [r W, (r + 1) W))
            nat_ins, nat_refs = [], []
            for _ in range(2):
                nat = _ids_with_runs(gen, s).clamp(max=vmax)
                nat_ins.append(
                    up(
                        nat.reshape(R, w).to(torch.int32),
                        ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, None)),
                    )
                )
                nat_refs.append(
                    [
                        _ref_rows(w_host, nat[r * w : (r + 1) * w], c).reshape(1, w, DIM_CHIP)
                        for r in range(R)
                        for c in range(C)
                    ]
                )
            kw = dict(layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=DRAM, max_grid=None)
            res[f"nat{chunk}"] = _case(
                mesh, lambda v, nat_ins=nat_ins, kw=kw: ttnn.bringup.ds41.embedding(nat_ins[v], weight, **kw), nat_refs
            )

        # the served-row writes: index row [1, n W] (values < chunk, runs) into [chunk, width] bf16 rows, RM out
        for chunk, width, n in ((8192, 512, 1), (8192, 128, 1), (5120, 32, 1), (8192, 128, 4)):
            w = chunk // R
            rows_host = (torch.randn(R * C, chunk, width, generator=gen) * 2).to(torch.bfloat16)
            rows = up(
                rows_host.reshape(R, C, chunk, width),
                ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, 1)),
                dtype=ttnn.bfloat16,
            )
            rows2 = ttnn.reshape(rows, [chunk, width])
            ins, refs = [], []
            for _ in range(2):
                idx = torch.randint(0, chunk, (R, n * w), generator=gen, dtype=torch.int64)
                idx[:, 5:40] = 17
                idx[:, 100:103] = chunk - 1
                ins.append(
                    up(
                        idx.reshape(R, 1, n * w).to(torch.int32),
                        ttnn.ShardTensor2dMesh(mesh, mesh_shape=(R, C), dims=(0, None)),
                    )
                )
                refs.append([rows_host[r * C + c][idx[r]].reshape(1, n * w, width) for r in range(R) for c in range(C)])
            for gname, grid in (("full", None), ("11x10", max_grid(mesh))):

                def rm_call(v, ins=ins, rows2=rows2, grid=grid, n=n, w=w):
                    return ttnn.bringup.ds41.embedding(
                        ttnn.reshape(ins[v], [1, n * w]),
                        rows2,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        dtype=ttnn.bfloat16,
                        memory_config=DRAM,
                        max_grid=grid,
                    )

                res[f"rm{width}_{chunk}_n{n}_{gname}"] = _case(mesh, rm_call, refs)
    finally:
        for t in tens:
            if t.is_allocated():
                ttnn.deallocate(t)
        ttnn.deallocate(weight)
    for k, r in res.items():
        print(f"[p15b] {k}: {r}")
    bad = {k: r for k, r in res.items() if r["mismatch"] or r["repeat"] or r.get("growth", 0)}
    assert not bad, f"(mismatch, repeat, growth) off: {bad}"

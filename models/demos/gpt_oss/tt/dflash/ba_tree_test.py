# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""(DFLASH_LANE_TREE) the lane verify's block attention with tree users (BA_LANE_TREE, kernels/lane_tree.hpp), one chip:
full-attention (as BatchedVerify builds it under the T=1 serve flags: DYN pool, tq2 / ba3 from 16 users, lane pipe
below) and sliding-window (128) programs, per lane width:
  1. chain users' outputs bit-identical to the program without BA_LANE_TREE;
  2. tree users vs a float64 reference attending each row's ancestors only (window from the depth): error at the
     chain users' level;
  3. invariance: a non-ancestor slot's K / V changed -> the rows that must not see it bit-identical, the others not.

    python3 -m models.demos.gpt_oss.tt.dflash.ba_tree_test [--lanes 4,8,12,16] [--device 0]
"""

import argparse
import os

import torch

import ttnn

from . import block_attention as bam
from .batched import _UserBlockAttention

NH, NKV, HD, BS, M = 16, 2, 64, 64, 8  # local heads / kv heads of one TP4 device, head dim, page, block rows
SCALE = 0.125

DEPTH = [0, 1, 2, 3, 3, 2, 1, 2]
ANC = [{0}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3}, {0, 1, 2, 4}, {0, 1, 5}, {0, 6}, {0, 6, 7}]
FLAG = 0x40000000


def build(mesh, users, swin):
    grid = mesh.compute_with_storage_grid_size()
    if swin:
        per = min(users, grid.x * grid.y // bam.BlockAttention.cores_needed(NKV, M, 1))
        return _UserBlockAttention(mesh, users, M, NH, NKV, HD, BS, per, 1, swin=swin)
    slices, budget = 3, min(grid.x * grid.y, 96)
    tq2 = (os.environ.get("DFLASH_BA_TQ2", "0") == "1" and users >= int(os.environ.get("DFLASH_TQ2_MIN_USERS", "0"))
           and users * bam.BlockAttention.cores_needed(NKV, M, 8, True) >= budget)  # fmt: skip
    per = min(users, budget // bam.BlockAttention.cores_needed(NKV, M, slices, tq2))
    uba = _UserBlockAttention(mesh, users, M, NH, NKV, HD, BS, per, slices, fill=budget, tq2=tq2)
    if os.environ.get("DFLASH_BA_LANE_PIPE", "0") == "1" and not tq2:
        for inst in uba.inst.values():
            inst.lane_pipe = True
    return uba


def run(uba, mesh, q, k, v, pos, pt, sinks, rows):
    out = ttnn.empty([1, 1, rows, NH * HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                     memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
    for p0, n, s in uba.programs:
        inst = uba.inst[(n, s)]
        kernels, cbs, tio = inst.parts(q, k, v, pos, pt, sinks, SCALE, wait=(uba.WAIT_SEM, 0), user=(p0, uba.users),
                                       out=out)  # fmt: skip
        sems = inst.semaphores() + [ttnn.SemaphoreDescriptor(uba.WAIT_SEM, ttnn.CoreType.WORKER, inst.cores, 0)]
        ttnn.generic_op([t for t in tio if t is not out] + [out],
                        ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))  # fmt: skip
    ttnn.synchronize_device(mesh)
    r = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(rows, NH * HD)
    out.deallocate(True)
    return r


def reference(u, L, start, tree, swin, pt, kd, vd, qd, sinks):
    """float64: user u's 8 rows [8, NH * HD]."""
    sink = sinks[:, 0].double() * SCALE
    n = start + M
    pages = pt[u, : (n + BS - 1) // BS].long()
    ku = kd[pages].permute(1, 0, 2, 3).reshape(NKV, -1, HD)[:, :n].double()
    vu = vd[pages].permute(1, 0, 2, 3).reshape(NKV, -1, HD)[:, :n].double()
    o = torch.zeros(M, NH * HD, dtype=torch.float64)
    for i in range(M):
        if tree:
            keys = list(range(start)) + [start + x for x in sorted(ANC[i])]
            lp = start + DEPTH[i]
        else:
            keys = list(range(start + i + 1))
            lp = start + i
        if swin:
            keys = [p for p in keys if p >= lp + 1 - swin]
        r = i * L + u
        for g in range(NKV):
            hs = list(range(g * NH // NKV, (g + 1) * NH // NKV))
            s = (qd[0, hs, r].double() @ ku[g, keys].T) * SCALE
            m = torch.maximum(s.max(dim=1).values, sink[hs])
            w = torch.exp(s - m[:, None])
            den = w.sum(dim=1) + torch.exp(sink[hs] - m)
            og = (w @ vu[g, keys]) / den[:, None]
            for a, h in enumerate(hs):
                o[i, h * HD : (h + 1) * HD] = og[a]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", default="4,8,12,16")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    for k_, v_ in (("DFLASH_BA_DYN", "1"), ("DFLASH_BA_DYN_CAP", "4"), ("DFLASH_BA_DYN_CAP_S", "1"), ("BA_LMM", "1"),
                   ("DFLASH_BA_TQ2", "1"), ("DFLASH_BA3", "1"), ("BA3_G", "4"), ("DFLASH_TQ2_MIN_USERS", "16"),
                   ("DFLASH_BA_LANE_PIPE", "1")):  # fmt: skip
        os.environ.setdefault(k_, v_)
    bam.G_BA3 = int(os.environ["BA3_G"])
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[a.device], l1_small_size=16384,
                                 trace_region_size=8 << 20)  # fmt: skip
    rep = ttnn.ReplicateTensorToMesh(mesh)
    back = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
    g = torch.Generator().manual_seed(1)
    ok = True
    try:
        for L in [int(x) for x in a.lanes.split(",")]:
            # starts: across 32-position chunks (the block in one or two chunks), short and long histories
            starts = [[100, 3000, 4093, 2526, 30, 5000, 1278, 7, 2047, 3333, 60, 4500, 1000, 6000, 125, 222][u % 16] + u
                      for u in range(L)]  # fmt: skip
            tree_u = [u for u in range(L) if u % 4 != 3]
            bpu = (max(starts) + M + BS - 1) // BS
            nblocks = L * bpu + 1
            pt = (1 + torch.randperm(nblocks - 1, generator=g)[: L * bpu]).reshape(L, bpu).to(torch.int32)
            kh = torch.randn(nblocks, NKV, BS, HD, generator=g)
            vh = torch.randn(nblocks, NKV, BS, HD, generator=g)
            mk = lambda x: ttnn.from_torch(
                x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            kt, vt = mk(kh), mk(vh)
            kd, vd = back(kt).float(), back(vt).float()
            sinks = torch.zeros(NH, 32)
            sinks[:, 0] = (torch.rand(NH, generator=g) * 4 - 2) / SCALE
            sk = ttnn.from_torch(sinks, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip
            rows = L * M
            q = torch.randn(1, NH + NKV, rows, HD, generator=g) * 0.6
            dq = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip
            qd = back(dq).float()
            pos = [starts[u] + i for u in range(L) for i in range(M)]
            posf = list(pos)
            for u in tree_u:
                posf[8 * u] |= FLAG
            mkp = lambda p: ttnn.from_torch(torch.tensor(p, dtype=torch.int64).to(torch.int32), dtype=ttnn.int32,
                                            layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)  # fmt: skip
            dpos, dposf = mkp(pos), mkp(posf)
            dpt = ttnn.from_torch(pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)
            for swin in (0, 128):
                base = build(mesh, L, swin)
                tree = build(mesh, L, swin)
                for inst in tree.inst.values():
                    inst.lane_tree = True
                o_base = run(base, mesh, dq, kt, vt, dpos, dpt, sk, rows)
                o_tree = run(tree, mesh, dq, kt, vt, dposf, dpt, sk, rows)
                o_tree0 = run(tree, mesh, dq, kt, vt, dpos, dpt, sk, rows)  # (no flags: the chain)
                rms = o_base.double().pow(2).mean().sqrt().item()
                chain_u = [u for u in range(L) if u not in tree_u]
                same = all(torch.equal(o_base.reshape(M, L, -1)[:, u], o_tree.reshape(M, L, -1)[:, u]) for u in chain_u)
                same0 = torch.equal(o_base, o_tree0)
                e_chain = max((o_base.reshape(M, L, -1)[:, u].double() - reference(u, L, starts[u], False, swin, pt, kd, vd, qd, sinks)).abs().max().item() / rms for u in range(L))  # fmt: skip
                e_tree = max((o_tree.reshape(M, L, -1)[:, u].double() - reference(u, L, starts[u], True, swin, pt, kd, vd, qd, sinks)).abs().max().item() / rms for u in tree_u)  # fmt: skip
                # tree rows really differ from the chain where a non-ancestor slot was visible
                diff_rows = sum(int(not torch.equal(o_base.reshape(M, L, -1)[i, u], o_tree.reshape(M, L, -1)[i, u]))
                                for u in tree_u for i in range(M))  # fmt: skip
                # invariance: slot x's K / V changed for every tree user
                inv_bad = inv_moved = 0
                for x in (1, 2, 3, 6):
                    k2, v2 = kh.clone(), vh.clone()
                    for u in tree_u:
                        p = starts[u] + x
                        b = int(pt[u, p // BS])
                        k2[b, :, p % BS] = torch.randn(NKV, HD, generator=g) * 3
                        v2[b, :, p % BS] = torch.randn(NKV, HD, generator=g) * 3
                    kt2, vt2 = mk(k2), mk(v2)
                    o2 = run(tree, mesh, dq, kt2, vt2, dposf, dpt, sk, rows)
                    kt2.deallocate(True)
                    vt2.deallocate(True)
                    for u in tree_u:
                        for i in range(M):
                            eq = torch.equal(o2.reshape(M, L, -1)[i, u], o_tree.reshape(M, L, -1)[i, u])
                            sees = x in ANC[i]
                            if swin and starts[u] + x < starts[u] + DEPTH[i] + 1 - swin:
                                sees = False
                            inv_bad += int(eq == sees)
                            inv_moved += int(not eq)
                good = same and same0 and inv_bad == 0 and e_tree < max(4 * e_chain, 0.02)
                ok = ok and good
                print(f"L {L} swin {swin} programs {tree.programs}: chain users identical {same}, no-flag identical "
                      f"{same0}, err chain {e_chain:.2e} tree {e_tree:.2e}, tree rows changed {diff_rows}, "
                      f"invariance violations {inv_bad} (rows changed {inv_moved}) -> {'OK' if good else 'FAIL'}",
                      flush=True)  # fmt: skip
            for t_ in (dq, dpos, dposf, dpt, kt, vt, sk):
                t_.deallocate(True)
    finally:
        ttnn.close_mesh_device(mesh)
    print("BA_TREE_TEST", "PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()

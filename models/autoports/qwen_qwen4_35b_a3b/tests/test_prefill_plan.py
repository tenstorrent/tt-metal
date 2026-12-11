# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MoE routing plan on device (tt/prefill_xp.PfPlan, kernels/prefill/pf_plan_dm.cpp) == the host plan, bitwise:
random top-8 ids (distinct per token, skewed popularity; garbage past S) and weights; the experts table (xp_tables)
and the item table (PfExperts.items + item_table) read back from every chip. Then the device path end to end: the ids
from ttnn.topk on random logits, all-gathered as in Prefill.moe, through PfPlan, vs the host plan of the same ids.
Timing per call (--reps).

  tools/devjob.sh pf_plan 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_plan.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import DRAM, up_rep  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import PfExperts, PfPlan, xp_tables  # noqa: E402


def host_plan(xpk, ids, wts, S, Sp, sh, skip_pad=False):
    plan, tab = xp_tables(ids[:S], wts, S, Sp, shared=sh, skip_pad=skip_pad)
    return tab, xpk.item_table(xpk.items(plan))


def dev_plan(mesh, xpp, ids_t, wts, S, Sp, sh, skip_pad=False):
    wf = torch.zeros(8, Sp)
    wf[:, :S] = wts.t()
    w_t = up_rep(mesh, wf, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    tab_t = ttnn.empty([xpp.rows_max(Sp, sh), 96], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM)
    items = xpp.xpk.items_buffer()
    xpp.run(ids_t, w_t, tab_t, items, S, Sp, shared=sh, skip_pad=skip_pad)
    ttnn.synchronize_device(mesh)
    tabs = [ttnn.to_torch(t).reshape(-1, 96).to(torch.int32) for t in ttnn.get_device_tensors(tab_t)]
    its = [ttnn.to_torch(t).reshape(len(xpp.xpk.cores), -1).to(torch.int32) for t in ttnn.get_device_tensors(items)]
    for t in (w_t, tab_t, items):
        ttnn.deallocate(t)
    return tabs, its


def compare(name, tab, itab, tabs, its):
    ok = True
    for c, (td, it) in enumerate(zip(tabs, its)):
        a = torch.equal(td[: tab.shape[0]], tab)
        b = torch.equal(it, itab)
        if not (a and b):
            bad = (td[: tab.shape[0]] != tab).any(1).nonzero().flatten()[:5].tolist()
            print(f"  {name} chip {c}: table {a} (rows differing {bad}), items {b}")
        ok &= a and b
    print(f"{name}: table rows {tab.shape[0]}, chips {len(tabs)}: {'equal' if ok else 'DIFFERENT'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    mesh = open_mesh()
    ok = True
    try:
        xpk = PfExperts(mesh, None, mb=12, items_dram=True)
        xpp = PfPlan(mesh, xpk)
        cases = [(8192, 8192, True, 1.0), (8000, 8192, True, 3.0), (1000, 1024, True, 1.0), (1024, 1024, False, 0.3),
                 (200, 256, True, 6.0), (2048, 2048, True, 10.0), (150, 160, True, 1.0), (150, 256, True, 1.0),
                 (31, 32, True, 1.0)]  # fmt: skip
        for i, (S, Sp, sh, skew) in enumerate(cases):
            g = torch.Generator().manual_seed(i)
            pop = torch.rand(256, generator=g) ** skew
            ids = torch.stack([torch.multinomial(pop, 8, replacement=False, generator=g) for _ in range(Sp)])
            ids[S:] = torch.randint(0, 256, (Sp - S, 8), generator=g)
            wts = torch.softmax(torch.randn(S, 8, generator=g), -1)
            for sk in (False, True):
                tab, itab = host_plan(xpk, ids, wts, S, Sp, sh, sk)
                for dt in (ttnn.uint32, ttnn.uint16):
                    ids_t = up_rep(mesh, ids.reshape(1, 1, Sp, 8).to(torch.int32), dt, ttnn.TILE_LAYOUT)
                    tabs, its = dev_plan(mesh, xpp, ids_t, wts, S, Sp, sh, sk)
                    ok &= compare(f"upload S {S} Sp {Sp} shared {sh} skew {skew} {dt} skip_pad {sk}", tab, itab, tabs,
                                  its)  # fmt: skip
                    ttnn.deallocate(ids_t)
        # end to end: ttnn.topk on token-split logits, all-gathered (Prefill.moe's path)
        for S, Sp in ((8192, 8192), (1000, 1024), (150, 160)):
            g = torch.Generator().manual_seed(100 + S)
            lg = torch.randn(Sp, 256, generator=g) * 2
            lg_t = ttnn.to_device(ttnn.from_torch(lg.reshape(4, 1, Sp // 4, 256), dtype=ttnn.float32,
                                                  layout=ttnn.TILE_LAYOUT,
                                                  mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)), mesh)  # fmt: skip
            v, i = ttnn.topk(lg_t, 8, dim=-1, largest=True, sorted=True, stable=True)
            ids_g = ttnn.all_gather(i, 2, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=DRAM)
            ih = torch.cat(
                [ttnn.to_torch(x).reshape(-1, x.shape[-1])[:, :8].long() for x in ttnn.get_device_tensors(i)]
            )
            vh = torch.cat(
                [ttnn.to_torch(x).float().reshape(-1, x.shape[-1])[:, :8] for x in ttnn.get_device_tensors(v)]
            )
            print(f"topk ids {i.dtype}, gathered {list(ids_g.shape)}", flush=True)
            wts = torch.softmax(vh[:S], -1)
            tab, itab = host_plan(xpk, ih, wts, S, Sp, True)
            tabs, its = dev_plan(mesh, xpp, ids_g, wts, S, Sp, True)
            ok &= compare(f"topk + all_gather S {S} Sp {Sp}", tab, itab, tabs, its)
            if a.reps:
                wf = torch.zeros(8, Sp)
                wf[:, :S] = wts.t()
                w_t = up_rep(mesh, wf, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
                tab_t = ttnn.empty([xpp.rows_max(Sp), 96], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM)
                items = xpk.items_buffer()
                xpp.run(ids_g, w_t, tab_t, items, S, Sp)
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    xpp.run(ids_g, w_t, tab_t, items, S, Sp)
                ttnn.synchronize_device(mesh)
                dt = (time.perf_counter() - t0) / a.reps
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    host_plan(xpk, ih, wts, S, Sp, True)
                hdt = (time.perf_counter() - t0) / a.reps
                print(f"time Sp {Sp}: device plan {dt * 1e3:.3f} ms / call, host plan (tables + items, no upload) "
                      f"{hdt * 1e3:.3f} ms", flush=True)  # fmt: skip
            for t in (lg_t, v, i, ids_g):
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()

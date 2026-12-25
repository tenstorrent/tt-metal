# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Error and traced time of the text MLP: mm_col + ttnn.linear against mlp_ring, on random data.

    python mlp_ring_probe.py --rows 1056 --dbg 0,1,2 --plans 4.3,2.4"""

import argparse
import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt import mlp as mlp_mod
from models.demos.pplx_embed_v2_context.tt import mlp_ring as ring
from models.demos.pplx_embed_v2_context.tt import mm_config as mc
from models.demos.pplx_embed_v2_context.tt import mm_col, placement


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="1056")
    p.add_argument("--dbg", default="0")
    p.add_argument("--plans", default="")
    p.add_argument("--set", nargs="*", default=[], help="NAME=int,... of tt/mlp_ring.py; one variant each")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--log", type=int, default=1)
    p.add_argument("--stored", type=int, default=1, help="gate/up weight stored in panels")
    p.add_argument("--base", type=int, default=1)
    a = p.parse_args()
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    mem, dram, b16, b8 = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, ttnn.bfloat8_b
    torch.manual_seed(0)
    K, H = 1024, 3584
    wg, wu, wd = torch.randn(H, K) * 0.04, torch.randn(H, K) * 0.04, torch.randn(K, H) * 0.02

    def up(t, dt, m):
        return ttnn.from_torch(
            t[None, None].contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m
        )

    W1, W2 = up(mlp_mod.swiglu_interleave(wg, wu).T, b8, dram), up(wd.T, b8, dram)

    stored = {pw: ring.panels(W1, pw) for pw in (2, 4)}

    def report(name, M, ref, fn):
        for _ in range(2):
            y = fn()
            if y is None:
                raise RuntimeError("does not fit")
        if name.startswith("ring") and a.log:
            g = dev.compute_with_storage_grid_size()
            lt = ttnn.from_torch(
                torch.zeros(1, 1, g.x * g.y, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ring.LOG[0] = lt
            for _ in range(3):
                ttnn.deallocate(fn())
            t = ttnn.to_torch(lt).view(-1, 16).double() / 1350
            snd = t[t[:, 4] > 0]
            print(
                f"LOG senders ({len(snd)}), us in all panels, median: first issue to landed {snd[:, 3].median():.1f}, issue "
                f"{snd[:, 6].median():.1f}, multicast {snd[:, 4].median():.1f}"
            )
            ring.LOG[0] = None
            ttnn.deallocate(lt)
            names = {
                0: "x in",
                1: "w1 first",
                2: "w1 last",
                8: "w2 read",
                9: "w2 in",
                10: "swiglu",
                11: "step 0",
                12: "ring",
                13: "end",
            }
            print(
                "LOG us at 1.35 GHz, min/median/max: "
                + ", ".join(
                    f"{n} {t[:, i].min():.1f}/{t[:, i].median():.1f}/{t[:, i].max():.1f}" for i, n in names.items()
                ),
                flush=True,
            )
        got = ttnn.to_torch(y).float()[0, 0]
        ttnn.deallocate(y)
        cos = torch.nn.functional.cosine_similarity(got.double(), ref.double(), dim=-1)
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(a.n):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ts = []
        for _ in range(4):
            t = time.perf_counter()
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            ts.append(time.perf_counter() - t)
        ttnn.release_trace(dev, tid)
        # tile rows and 8-column blocks with a large error say where a wrong result comes from
        e = (got - ref).pow(2).mean(-1).sqrt() / ref.pow(2).mean().sqrt()
        ec = (got - ref).pow(2).mean(0).sqrt().view(-1, 32).mean(-1) / ref.pow(2).mean().sqrt()
        print(
            f"RES M={M} {name:28s} {min(ts) / a.n * 1e6:7.1f} us  rel err {e.mean():.4f} cos min {cos.min():.6f}  "
            f"bad rows {[i for i, v in enumerate(e.view(-1, 32).mean(-1).tolist()) if v > 0.1][:12]} "
            f"bad cols {[i for i, v in enumerate(ec.tolist()) if v > 0.1][:12]}",
            flush=True,
        )

    try:
        for M in map(int, a.rows.split(",")):
            x = torch.randn(M, K)
            x[:8] *= torch.linspace(1, 300, 8)[:, None]  # gates far outside the range of real ones too
            f = torch.nn.functional
            ref = (f.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
            tx = up(x, b8, mem)
            with placement.few_rows(M, True):

                def old():
                    h = mm_col.col_matmul(
                        tx,
                        W1,
                        out_dtype=b8,
                        fidelity="lofi",
                        swiglu=True,
                        memory_config=placement.mem(dev, (M, H), b8, "mlp"),
                    )
                    y = ttnn.linear(
                        h,
                        W2,
                        **mc.prefill_linear_kwargs(
                            dev,
                            M,
                            H,
                            K,
                            act_dtype=b8,
                            w_dtype=b8,
                            out_dtype=b16,
                            fidelity="lofi",
                            fp32_acc=True,
                            memory_config=mem,
                        ),
                    )
                    ttnn.deallocate(h)
                    return y

                if a.base:
                    report("mm_col + linear", M, ref, old)
                for s in a.set or [""]:
                    for kv in filter(None, s.split(",")):
                        setattr(ring, kv.split("=")[0], int(kv.split("=")[1]))
                    for pl in a.plans.split(","):
                        for d in map(int, a.dbg.split(",")):
                            long = stored if a.stored else None
                            ring.FORCE, ring.DBG = pl, d
                            try:
                                report(
                                    f"ring {s} plan {pl or 'auto'} dbg {d}",
                                    M,
                                    ref,
                                    lambda: ring.mlp_ring(tx, W1, W2, mem, long),
                                )
                            except Exception as ex:  # noqa: BLE001
                                print(f"RES M={M} plan {pl} dbg {d} FAILED {str(ex)[:300]}", flush=True)
            ttnn.deallocate(tx)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()

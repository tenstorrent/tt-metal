"""L1_SMALL growth of the shape-stable MQA prefill per distinct prefix length (rc_served4, fad8742fa3f: 'Out of Memory
... L1_SMALL' in stable._gather's all_gather after ~17 min of agentic traffic). Every all_gather program in the
program cache keeps its global semaphores in L1_SMALL, and _gather all-gathered [1, Lb / B, SUB, *] for each key
bucket Lb. One MQA layer, warm_p0_shapes-style calls (2-block scratch cache, page table [0], 32 rows ending at Lb):
(1) pieces off: L1_SMALL per bank after each call over every key bucket to 192K keys (kchunk past 128K), then a
    second sweep (cached: + 0 expected): bytes per new Lb;
(2) pieces on (NEMOCHONK_MQA_GATHER_PIECES=1): the same sweep at fresh buckets; FAIL unless L1_SMALL stops growing
    once the piece sizes are seen (0 B over the last 20 calls) and the total stays <= 2 KB per bank;
(3) gather_kv / gather_idx with pieces off vs on on random caches (Lb 2048 .. 131072, valid < Lb): bit-identical.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_l1small
"""
import os
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import stable as ST

ENV = "NEMOCHONK_MQA_GATHER_PIECES"


def l1s(mesh):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
    return int(v.total_bytes_allocated_per_bank), int(v.total_bytes_per_bank)


def main():
    os.environ["NEMOCHONK_PREFILL_P0_BUCKETS"] = "1"
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    nd = int(mesh.shape[1])
    fails = []
    try:
        w = P.prepare_mqa_weights(mesh, blk)
        cache = C.allocate(mesh, 2)
        B = cache.block_size
        T0 = 32
        h = ttnn.from_torch(torch.zeros(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        buckets = [(L + B - 1) // B * B for L in ST.key_buckets(196608)]

        def call(Lb):
            Tp = P.stable_rows(T0, nd, P.stable_row_cap(P.kchunk_len(Lb) or Lb))[1]
            p0 = Lb - Tp
            if p0 <= 0 or P.stable_plan(T0, nd, p0, B)[2] != Lb:
                return None
            y = P.mqa_prefill(w, h, cache, [0], p0, T0)
            ttnn.deallocate(y)
            ttnn.synchronize_device(mesh)
            return l1s(mesh)[0]

        a0, tot = l1s(mesh)
        print(f"L1_SMALL per bank: {a0} B allocated of {tot} at start", flush=True)
        # (1) pieces off
        os.environ[ENV] = "0"
        prev = a0
        for sweep in (1, 2):
            grow = 0
            for Lb in buckets:
                a = call(Lb)
                if a is None:
                    continue
                d = a - prev
                grow += d
                prev = a
                if sweep == 1:
                    print(f"OFF Lb {Lb}: L1_SMALL {a} B per bank (+{d})", flush=True)
            print(f"OFF sweep {sweep}: +{grow} B per bank over {len(buckets)} key buckets", flush=True)
        off_end = prev
        # (2) pieces on: the same buckets (their whole-Lb all_gathers are cached already; the pieces are new shapes)
        os.environ[ENV] = "1"
        deltas = []
        for Lb in buckets:
            a = call(Lb)
            if a is None:
                continue
            deltas.append((Lb, a - prev))
            prev = a
        print(f"ON: per-call L1_SMALL growth {deltas}", flush=True)
        on_total = sum(d for _, d in deltas)
        tail = sum(d for _, d in deltas[-20:])
        print(f"RES ON: +{on_total} B per bank in total, +{tail} over the last 20 calls (end {prev} of {tot}); OFF "
              f"grew +{off_end - a0}", flush=True)
        if tail != 0 or on_total > 2048:
            fails.append(f"pieces: L1_SMALL still grows (+{tail} over the last 20 calls, +{on_total} total)")
        ttnn.deallocate(h)
        ttnn.deallocate(cache.kv)
        ttnn.deallocate(cache.idx)
        # (3) bit-identity of the gathers
        Lmax = 131072
        nb = Lmax // B + 8
        kv = ttnn.rand([nb * C.SUB, C.KV_ROW], device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        kv_rm = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(kv)
        idx = ttnn.rand([nb, 1, C.SUB, C.IDX_D], device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        if C.IDX_DTYPE != ttnn.bfloat16:
            idx = ttnn.typecast(idx, C.IDX_DTYPE)
        rc = C.MQACache(kv=kv_rm, idx=idx, block_size=B, num_blocks=nb, nd=nd)
        perm = torch.randperm(nb, generator=torch.Generator().manual_seed(3)).tolist()
        for Lb, valid in ((2048, 2000), (10240, 9001), (81920, 81920 - 777), (131072, 131072 - 31)):
            pt = ST.page_table(mesh, perm[: Lb // B], Lb // B)
            res = {}
            for mode in ("0", "1"):
                os.environ[ENV] = mode
                g1 = ST.gather_kv(mesh, rc, pt, Lb, valid)
                g2 = ST.gather_idx(mesh, rc, pt, Lb, valid)
                res[mode] = ([ttnn.to_torch(t) for t in ttnn.get_device_tensors(g1)],
                             [ttnn.to_torch(ttnn.typecast(t, ttnn.bfloat16) if t.dtype != ttnn.bfloat16 else t)
                              for t in ttnn.get_device_tensors(g2)])
                ttnn.deallocate(g1)
                ttnn.deallocate(g2)
            same_kv = all(torch.equal(a, b) for a, b in zip(res["0"][0], res["1"][0]))
            same_ki = all(torch.equal(a, b) for a, b in zip(res["0"][1], res["1"][1]))
            print(f"RES gather Lb {Lb} valid {valid}: kv identical {same_kv}, idx identical {same_ki}", flush=True)
            if not (same_kv and same_ki):
                fails.append(f"gather Lb {Lb}")
            ttnn.deallocate(pt)
    finally:
        os.environ[ENV] = "0"
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

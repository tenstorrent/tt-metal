"""Row cap of the shape-stable MQA prefill (NEMOCHONK_MQA_ST_ELEMS, prefill.stable_plan): with the cap the rows per
chip at long keys drop (T0 6144 at Lb 65536: R 768 -> 128) so the [R, Lb] temporaries stay <= the cap; rows are
independent, so y and the caches must be bit-identical to the uncapped call.
Per case p0+n: the prefix [0, p0) is filled by the stable path (uncapped, 8192-row chunks); then the chunk runs
uncapped, then capped (each twice: compile, then warm), on the same caches; FAIL unless y (every chip's partial) and
the K/V + indexer cache rows of [0, p0 + n) are bit-identical. Prints R / passes / Lb per call and the warm times.
Run: python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_st_cap [cases]
"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.model import PREFILL_BUCKETS
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P

CAP = str(8 << 20)


def t0_bucket(n):
    for b in PREFILL_BUCKETS:
        if n <= b:
            return b
    raise ValueError(n)


def main():
    cases = sys.argv[1:] or ["59392+6144", "57344+8192", "40000+5000", "16397+3000", "3037+263"]
    cases = [tuple(int(x) for x in c.split("+")) for c in cases]
    os.environ["NEMOCHONK_PREFILL_P0_BUCKETS"] = "1"
    os.environ["NEMOCHONK_MQA_ST_ELEMS"] = "0"
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    nd = int(mesh.shape[1])
    fails = []
    try:
        w = P.prepare_mqa_weights(mesh, blk)
        total = max(p + n for p, n in cases)
        B = C.block_size_for(nd)
        nb = (total + B - 1) // B + 8
        h_all = G.synthetic_h(W, total, seed=11).bfloat16()

        def call(caches, pt_row, p0, n):
            T0 = t0_bucket(n)
            hp = torch.zeros(T0, 3072, dtype=torch.bfloat16)
            hp[:n] = h_all[p0:p0 + n]
            hd = ttnn.from_torch(hp.reshape(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            y = P.mqa_prefill(w, hd, caches, pt_row, p0, n)
            ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t) * 1e3
            ys = torch.stack([ttnn.to_torch(x) for x in ttnn.get_device_tensors(y)])
            ttnn.deallocate(y)
            ttnn.deallocate(hd)
            return ys, dt

        def cache_rows(caches, pt_row, n_rows):
            ptt = C.page_table_tensor(mesh, pt_row)
            n32 = (n_rows + 31) // 32 * 32
            kv = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, caches, ptt, n_rows))[0])
            ki = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, caches, ptt, n32))[0])
            return kv.reshape(n_rows, -1), ki.reshape(n32, -1)[:n_rows]

        for p0, n in cases:
            caches = C.allocate(mesh, nb)
            pt_row = torch.randperm(nb, generator=torch.Generator().manual_seed(5))[: (p0 + n + B - 1) // B].tolist()
            os.environ["NEMOCHONK_MQA_ST_ELEMS"] = "0"
            for c0 in range(0, p0, 8192):
                call(caches, pt_row, c0, min(8192, p0 - c0))
            res = {}
            for tag, cap in (("uncapped", "0"), ("capped", CAP)):
                os.environ["NEMOCHONK_MQA_ST_ELEMS"] = cap
                a = p0 % 32
                T0 = t0_bucket(n)
                T = T0 if (a == 0 or a + n <= T0) else T0 + 32
                R, Tp, Lb = P.stable_plan(T, nd, p0 - a, B)
                call(caches, pt_row, p0, n)  # compile
                ys, dt = call(caches, pt_row, p0, n)
                kv, ki = cache_rows(caches, pt_row, p0 + n)
                res[tag] = (ys, kv, ki)
                print(f"RUN {p0}+{n} {tag}: R {R} passes {Tp // (nd * R)} Lb {Lb} R*Lb {R * Lb / 2**20:.1f}M; "
                      f"warm {dt:.1f} ms per layer", flush=True)
            (y0, kv0, ki0), (y1, kv1, ki1) = res["uncapped"], res["capped"]
            same = [bool(torch.equal(y0, y1)), bool(torch.equal(kv0, kv1)), bool(torch.equal(ki0, ki1))]
            nd_y = int((y0 != y1).sum())
            print(f"RES {p0}+{n}: y identical {same[0]} (differ {nd_y} of {y0.numel()}, max abs "
                  f"{float((y0.float() - y1.float()).abs().max()):.3e}); kv cache identical {same[1]}; idx cache "
                  f"identical {same[2]}", flush=True)
            if not all(same):
                fails.append(f"{p0}+{n}")
            ttnn.deallocate(caches.kv)
            ttnn.deallocate(caches.idx)
    finally:
        os.environ["NEMOCHONK_MQA_ST_ELEMS"] = "0"
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

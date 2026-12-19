"""Key-chunked shape-stable MQA prefill (NEMOCHONK_MQA_ST_KCHUNK, prefill._st_attn_kchunk) vs the whole-Lb path.
(1) 32K, where both fit: prefix [0, 24576) by the stable path; then 24576+8192 (and the unaligned 24581+8000) with the
    whole-Lb path and the key-chunked one (forced: KCHUNK=16384 -> Kc 8192) on the same caches. y vs the fp8-indexer
    fp32 golden (rows of the last 1024 positions): rel err (Frobenius) and gain of both, and their difference. FAIL if
    the chunked path's rel err > 2 x the whole-Lb path's (lead's bound; then a model-level KL is due) or y has NaN.
(2) Peak DRAM (memwatch.Peak: allocator high-water mark over every op of the call) and warm ms per layer at Lb 32K,
    128K (both paths) and 1M (chunked; whole-Lb tried, OOM reported), on caches filled with random values (timing /
    memory only).
Run: python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_st_kchunk
"""
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import memwatch
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import test_p0_buckets as TB

KCH = "NEMOCHONK_MQA_ST_KCHUNK"


def relerr(d, r):
    return float((d.double() - r.double()).norm() / r.double().norm())


def main():
    os.environ["NEMOCHONK_PREFILL_P0_BUCKETS"] = "1"
    os.environ.pop("NEMOCHONK_MQA_ST_ELEMS", None)  # the default row cap (32M since 02944439a60)
    os.environ[KCH] = "0"
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    nd = int(mesh.shape[1])
    B = C.block_size_for(nd)
    fails = []
    try:
        w = P.prepare_mqa_weights(mesh, blk)

        def call(caches, pt_row, h_rows, p0, n, kch, peak=None):
            os.environ[KCH] = kch
            T0 = TB.t0_bucket(n)
            hp = torch.zeros(T0, 3072, dtype=torch.bfloat16)
            hp[:n] = h_rows
            hd = ttnn.from_torch(hp.reshape(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            if peak is not None:
                with memwatch.Peak(mesh, peak):
                    y = P.mqa_prefill(w, hd, caches, pt_row, p0, n)
                    ttnn.synchronize_device(mesh)
            else:
                y = P.mqa_prefill(w, hd, caches, pt_row, p0, n)
                ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t) * 1e3
            yt = sum(ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(y)).reshape(T0, 3072)[:n]
            ttnn.deallocate(y)
            ttnn.deallocate(hd)
            os.environ[KCH] = "0"
            return yt, dt

        # ---- (1) accuracy at 32K
        total = 32768
        nb = total // B + 8
        caches = C.allocate(mesh, nb)
        pt_row = torch.randperm(nb, generator=torch.Generator().manual_seed(5))[: total // B].tolist()
        h_all = G.synthetic_h(W, total, seed=11).bfloat16()
        with torch.no_grad():
            Pr = G.projections(W, h_all.float())
            Pr["qI"], Pr["kI"] = G.fp8_indexer(Pr["qI"], Pr["kI"])
        for c0 in range(0, 24576, 8192):
            call(caches, pt_row, h_all[c0:c0 + 8192], c0, 8192, "0")
        for p0, n in ((24576, 8192), (24581, 8000)):
            ys = {}
            for tag, kch in (("whole", "0"), ("kchunk", "16384")):
                call(caches, pt_row, h_all[p0:p0 + n], p0, n, kch)  # compile
                ys[tag], dt = call(caches, pt_row, h_all[p0:p0 + n], p0, n, kch)
                print(f"RUN 32K {p0}+{n} {tag}: warm {dt:.1f} ms per layer, NaN {bool(ys[tag].isnan().any())}",
                      flush=True)
                if ys[tag].isnan().any():
                    fails.append(f"{p0}+{n} {tag} NaN")
            r0 = p0 + n - 1024
            with torch.no_grad():
                g = TB.ref_y(W, Pr, r0, 1024)
            yw, yk = ys["whole"][-1024:], ys["kchunk"][-1024:]
            ew, ek, dd = relerr(yw, g), relerr(yk, g), relerr(yk, yw)
            print(f"RES 32K {p0}+{n} (rows {r0}..{p0 + n - 1} vs the fp8 golden): whole rel err {ew:.3e} gain "
                  f"{TB.gain(yw, g):.5f}; kchunk rel err {ek:.3e} gain {TB.gain(yk, g):.5f}; kchunk vs whole "
                  f"{dd:.3e} (all rows {relerr(ys['kchunk'], ys['whole']):.3e}, PCC {TB.pcc(ys['kchunk'], ys['whole']):.6f})",
                  flush=True)
            if ek > 2 * ew:
                fails.append(f"{p0}+{n}: kchunk rel err {ek:.3e} > 2 x whole {ew:.3e}")
        ttnn.deallocate(caches.kv)
        ttnn.deallocate(caches.idx)
        del Pr

        # ---- (2) peak and time at 32K, 128K, 1M (random caches)
        for Lb, tags in ((32768, (("whole", "0"), ("kchunk", "16384"))),
                         (131072, (("whole", "0"), ("kchunk", "65536"))),
                         (1048576, (("kchunk", "131072"), ("whole", "0")))):
            nb = Lb // B + 8
            kv = ttnn.rand([nb * C.SUB, C.KV_ROW], device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            kv_rm = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(kv)
            kv = kv_rm
            idx = ttnn.rand([nb, 1, C.SUB, C.IDX_D], device=mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            if C.IDX_DTYPE != ttnn.bfloat16:
                idx = ttnn.typecast(idx, C.IDX_DTYPE)
            caches = C.MQACache(kv=kv, idx=idx, block_size=B, num_blocks=nb, nd=nd)
            pt_row = list(range(Lb // B))
            p0, n = Lb - 8192, 8192
            h = h_all[:n]
            memwatch.log(mesh, f"Lb {Lb} caches allocated")
            for tag, kch in tags:
                try:
                    call(caches, pt_row, h, p0, n, kch)  # compile
                    y, dt = call(caches, pt_row, h, p0, n, kch)
                    call(caches, pt_row, h, p0, n, kch, peak=f"Lb {Lb} {tag}")
                    print(f"RUN Lb {Lb} {tag}: warm {dt:.1f} ms per layer (8192-row chunk), NaN "
                          f"{bool(y.isnan().any())}", flush=True)
                except RuntimeError as e:
                    print(f"RUN Lb {Lb} {tag}: raised {str(e).splitlines()[-1][:300]}", flush=True)
                    if tag == "kchunk":
                        fails.append(f"Lb {Lb} kchunk raised")
            ttnn.deallocate(kv)
            ttnn.deallocate(idx)
    finally:
        os.environ[KCH] = "0"
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

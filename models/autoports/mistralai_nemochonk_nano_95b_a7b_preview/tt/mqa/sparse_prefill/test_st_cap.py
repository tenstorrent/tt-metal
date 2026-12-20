"""Row cap of the shape-stable MQA prefill (NEMOCHONK_MQA_ST_ELEMS, prefill.stable_plan): with the cap the rows per
chip at long keys drop (T0 6144 at Lb 65536: R 768 -> 128) so the [R, Lb] temporaries stay <= the cap; rows are
independent, so y and the caches must be bit-identical to the uncapped call.
Per case p0+n: the prefix [0, p0) is filled by the stable path (uncapped, 8192-row chunks); then the chunk runs
uncapped, then with each cap (each twice: compile, then warm; a third call under memwatch.Peak for the DRAM
high-water mark), on the same caches; FAIL unless y and the K/V + indexer cache rows of [0, p0 + n) are bit-identical.
y = the sum of the chips' partials (what the caller's all-reduce returns; a row's partial is nonzero on the chip that
owns it only, and ownership is row // R within a pass, so it moves with R: stcap_t1 compared the partials chip by chip
and failed on exactly the moved rows, 2 x 3072 elements per moved row). Also checked: each chip's partial equals the
uncapped one on the rows it owns in both. Prints R / passes / Lb per call, the warm times and the peaks.
Caps: env STCAP_CAPS (comma list of NEMOCHONK_MQA_ST_ELEMS values; default 8388608,33554432).
A/B instead of caps: STCAP_AB="V1=a,V2=b;V1=c,V2=d" (settings separated by ';', each a comma list of VAR=value):
every run at the default cap, the first setting the reference; the same identity checks (y, caches, per-chip
partials) against it.
Run: python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_st_cap [cases]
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
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.model import PREFILL_BUCKETS
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P

CAPS = os.environ.get("STCAP_CAPS", f"{8 << 20},{32 << 20}").split(",")
AB = os.environ.get("STCAP_AB")


def runs():
    if AB:
        out = []
        for st in AB.split(";"):
            env = dict(kv.split("=", 1) for kv in st.split(","))
            out.append((st, {**env, "NEMOCHONK_MQA_ST_ELEMS": str(32 << 20)}))
        return out
    return [("uncapped", {"NEMOCHONK_MQA_ST_ELEMS": "0"})] + [(f"cap {c}", {"NEMOCHONK_MQA_ST_ELEMS": c}) for c in CAPS]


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

        def call(caches, pt_row, p0, n, peak=None):
            T0 = t0_bucket(n)
            hp = torch.zeros(T0, 3072, dtype=torch.bfloat16)
            hp[:n] = h_all[p0:p0 + n]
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
            a = p0 % 32
            T0 = t0_bucket(n)
            T = T0 if (a == 0 or a + n <= T0) else T0 + 32
            for tag, env in runs():
                os.environ.update(env)
                R, Tp, Lb = P.stable_plan(T, nd, p0 - a, B)
                call(caches, pt_row, p0, n)  # compile
                ys, dt = call(caches, pt_row, p0, n)
                call(caches, pt_row, p0, n, peak=f"{p0}+{n} {tag}")
                kv, ki = cache_rows(caches, pt_row, p0 + n)
                # owner chip of each of the T0 output rows (input row a + i of the T padded rows)
                own = torch.tensor([((a + i) % (nd * R)) // R for i in range(T0)])
                res[tag] = (ys, kv, ki, own)
                print(f"RUN {p0}+{n} {tag}: R {R} passes {Tp // (nd * R)} Lb {Lb} R*Lb {R * Lb / 2**20:.1f}M; "
                      f"warm {dt:.1f} ms per layer", flush=True)
            y0, kv0, ki0, own0 = res[runs()[0][0]]
            s0 = y0.float().sum(0)
            for tag in list(res)[1:]:
                y1, kv1, ki1, own1 = res[tag]
                s1 = y1.float().sum(0)
                same = [bool(torch.equal(s0, s1)), bool(torch.equal(kv0, kv1)), bool(torch.equal(ki0, ki1))]
                nd_y = int((s0 != s1).sum())
                both = own0 == own1  # rows owned by the same chip with and without the cap
                y0r, y1r = y0.reshape(nd, -1, T0, 3072), y1.reshape(nd, -1, T0, 3072)
                own_ok = all(bool(torch.equal(y0r[c][:, (own0 == c) & both], y1r[c][:, (own0 == c) & both]))
                             for c in range(nd))
                pc = int((y0 != y1).sum())
                print(f"RES {p0}+{n} {tag}: y (chip sum) identical {same[0]} (differ {nd_y} of {s0.numel()}, max abs "
                      f"{float((s0 - s1).abs().max()):.3e}); kv cache identical {same[1]}; idx cache identical "
                      f"{same[2]}; per-chip partials: {pc} elements differ, rows whose owner moved {int((~both).sum())}"
                      f" of {T0} (x 2 chips x 3072 = {int((~both).sum()) * 2 * 3072}), owner rows identical "
                      f"{own_ok}", flush=True)
                if not (all(same) and own_ok):
                    fails.append(f"{p0}+{n} {tag}")
            ttnn.deallocate(caches.kv)
            ttnn.deallocate(caches.idx)
    finally:
        os.environ["NEMOCHONK_MQA_ST_ELEMS"] = "0"
        if AB:
            for st in AB.split(";"):
                for kv in st.split(","):
                    os.environ.pop(kv.split("=", 1)[0], None)
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

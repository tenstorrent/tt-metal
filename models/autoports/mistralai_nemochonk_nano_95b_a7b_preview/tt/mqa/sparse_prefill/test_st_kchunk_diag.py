"""Diagnostic of the key-chunked stable path's y gain (stkc_t2: 0.994 vs the fp8 golden at 32K where the whole-Lb path
gives 1.0006). 24576+8192 on the same caches (prefix by the whole path), Lb 32768: whole, then key-chunked with the
largest chunk Kc 32768 (one chunk: no combine), 16384 (2) and 8192 (4) (NEMOCHONK_MQA_ST_KC). Prints per variant
gain / rel err vs the fp8 golden and rel diff vs whole and vs the one-chunk run; and the selections (prefill.DEBUG_KEEP:
whole per pass [nd R, Lb], chunked per (pass, chunk) [nd R, Kc], skipped chunks = none kept) vs the whole path's:
elements and rows that differ. One chunk == whole but more chunks shrink -> the combine; one chunk differs -> the
chunked scores / selection / SDPA with stats.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_st_kchunk_diag
"""
import os
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import test_p0_buckets as TB


def relerr(d, r):
    return float((d.double() - r.double()).norm() / r.double().norm())


def assemble(debug, Lb):
    """DEBUG_KEEP entries -> {pass first position: bool [nd R, Lb]}."""
    out = {}
    for key, m in debug:
        if isinstance(key, tuple):
            pos0, k0 = key
            full = out.setdefault(pos0, torch.zeros(m.shape[0], Lb, dtype=torch.bool))
            full[:, k0:k0 + m.shape[1]] = m
        else:
            out[key] = m[:, :Lb]
    return out


def main():
    os.environ["NEMOCHONK_PREFILL_P0_BUCKETS"] = "1"
    os.environ["NEMOCHONK_MQA_ST_KCHUNK"] = "0"
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    nd = int(mesh.shape[1])
    B = C.block_size_for(nd)
    try:
        w = P.prepare_mqa_weights(mesh, blk)

        def call(caches, pt_row, h_rows, p0, n):
            T0 = TB.t0_bucket(n)
            hp = torch.zeros(T0, 3072, dtype=torch.bfloat16)
            hp[:n] = h_rows
            hd = ttnn.from_torch(hp.reshape(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            y = P.mqa_prefill(w, hd, caches, pt_row, p0, n)
            yt = sum(ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(y)).reshape(T0, 3072)[:n]
            ttnn.deallocate(y)
            ttnn.deallocate(hd)
            return yt

        total, Lb = 32768, 32768
        nb = total // B + 8
        caches = C.allocate(mesh, nb)
        pt_row = torch.randperm(nb, generator=torch.Generator().manual_seed(5))[: total // B].tolist()
        h_all = G.synthetic_h(W, total, seed=11).bfloat16()
        with torch.no_grad():
            Pr = G.projections(W, h_all.float())
            Pr["qI"], Pr["kI"] = G.fp8_indexer(Pr["qI"], Pr["kI"])
        for c0 in range(0, 24576, 8192):
            call(caches, pt_row, h_all[c0:c0 + 8192], c0, 8192)
        p0, n = 24576, 8192
        ys, sels = {}, {}
        for tag, kch, kc in (("whole", "0", "8192"), ("kc32768", "16384", "32768"), ("kc16384", "16384", "16384"),
                             ("kc8192", "16384", "8192")):
            os.environ["NEMOCHONK_MQA_ST_KCHUNK"] = kch
            os.environ["NEMOCHONK_MQA_ST_KC"] = kc
            call(caches, pt_row, h_all[p0:p0 + n], p0, n)  # compile
            P.DEBUG_KEEP = []
            ys[tag] = call(caches, pt_row, h_all[p0:p0 + n], p0, n)
            sels[tag] = assemble(P.DEBUG_KEEP, Lb)
            P.DEBUG_KEEP = None
            print(f"RUN {tag}: passes {sorted(sels[tag])} rows per pass {[int(m.shape[0]) for m in sels[tag].values()]}"
                  f" kept per row mean {float(torch.stack([m.sum(-1).float().mean() for m in sels[tag].values()]).mean()):.1f}"
                  f", NaN {bool(ys[tag].isnan().any())}", flush=True)
        os.environ["NEMOCHONK_MQA_ST_KCHUNK"] = "0"
        os.environ.pop("NEMOCHONK_MQA_ST_KC", None)
        r0 = p0 + n - 1024
        with torch.no_grad():
            g = TB.ref_y(W, Pr, r0, 1024)
        for tag, y in ys.items():
            yl = y[-1024:]
            sw = sels["whole"]
            d_el = sum(int((sels[tag][k] != sw[k]).sum()) for k in sw if k in sels[tag])
            d_rows = sum(int((sels[tag][k] != sw[k]).any(-1).sum()) for k in sw if k in sels[tag])
            print(f"RES {tag}: vs fp8 golden (rows {r0}..) rel err {relerr(yl, g):.4e} gain {TB.gain(yl, g):.5f}; "
                  f"vs whole rel {relerr(y, ys['whole']):.3e} gain {TB.gain(y, ys['whole']):.5f}; vs kc32768 rel "
                  f"{relerr(y, ys['kc32768']):.3e} gain {TB.gain(y, ys['kc32768']):.5f}; selection vs whole: "
                  f"{d_el} elements, {d_rows} rows differ (same pass keys {sorted(sels[tag]) == sorted(sw)})",
                  flush=True)
        # per-row gain vs whole, by the number of chunks a row's selection spans (kc8192)
        yk, yw = ys["kc8192"], ys["whole"]
        sel = sels["kc8192"]
        span = {}
        for pos0, m in sel.items():
            for i in range(m.shape[0]):
                pos = pos0 + i - p0
                if 0 <= pos < n:
                    nz = m[i].nonzero().flatten()
                    span[pos] = len(set((nz // 8192).tolist()))
        for s in sorted(set(span.values())):
            rows = [r for r, v in span.items() if v == s]
            print(f"SPAN {s} chunks: {len(rows)} rows, kc8192 vs whole gain {TB.gain(yk[rows], yw[rows]):.5f} rel "
                  f"{relerr(yk[rows], yw[rows]):.3e}", flush=True)
        ttnn.deallocate(caches.kv)
        ttnn.deallocate(caches.idx)
    finally:
        CM.close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())

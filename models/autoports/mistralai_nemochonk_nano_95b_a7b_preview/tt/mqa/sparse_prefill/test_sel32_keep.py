"""Where does sel32.select()'s keep mask leave torch's (sel32_t4: 1647 / 15768 / 34697 elements at L 2080 / 4128 /
8192 although tau32 is bit-equal and the keep counts match)? On test_sel32's crafted rows (same seed / order):
A select() as is (keep = finite & ge(sc32, t32), t32 = bitcast(slice(sel32 out, col 0)), [R, 1] column broadcast);
T the device t32 read back vs the torch 2048th (bits);
B ge(sc32, repeat(t32 to [R, L])) (no broadcast);
C ge(sc32, t32 uploaded from torch) ([R, 1] broadcast, exact tau);
D ge(sc32, repeat(C's tau));
E ge on the uploaded fp32 x itself vs torch's tau (C again, on a fresh upload);
per variant: elements differing from torch, by row kind, and how many extra (device keeps, torch not) / missing.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_keep
"""
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as S
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import test_sel32 as T

TOPK = T.TOPK


def report(tag, keep_dev, keep_ref):
    d = keep_dev != keep_ref
    extra = int((keep_dev & ~keep_ref).sum())
    miss = int((~keep_dev & keep_ref).sum())
    print(f"  {tag}: differ {int(d.sum())} (extra {extra}, missing {miss}; rows {int(d.any(-1).sum())}) by kind "
          f"{ {k: int(d[k::8].sum()) for k in range(8)} }", flush=True)
    return int(d.sum())


def main():
    mesh = CM.open_mesh()
    fails = []
    try:
        nd = mesh.shape[1]
        R = 64
        gen = torch.Generator().manual_seed(0)
        for L in (2080, 4128, 8192):
            x = T.crafted(nd, R, L, gen)
            kth, keep_ref = T.ref(x)
            sc = T.shard(mesh, x.reshape(nd, 1, R, L), ttnn.float32)
            finite = ttnn.gt(sc, -1e30)
            keepA = S.select(sc, finite)
            # select's own t32, rebuilt the same way
            sc_b = ttnn.typecast(sc, ttnn.bfloat16)
            idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc_b, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
            last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
            last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
            last = ttnn.typecast(ttnn.minimum(last, float(L - 1)), ttnn.uint32)
            tau_b = ttnn.gather(sc_b, -1, last)
            out = S.tau32(sc, tau_b)
            t32 = ttnn.bitcast(ttnn.slice(out, [0, 0, 0, 0], [1, 1, R, 1]), ttnn.float32)
            t32h = T.down(t32, R, 1)[:, 0].float()
            okT = (t32h.view(torch.int32) == kth.contiguous().view(torch.int32)) | (torch.isinf(kth) & torch.isinf(t32h))
            print(f"L={L}: device t32 bit-equal to torch {int(okT.sum())}/{x.shape[0]} (kinds missing "
                  f"{ {k: int((~okT[k::8]).sum()) for k in range(8)} })", flush=True)
            dA = report("A select()", T.down(keepA, R, L) != 0, keep_ref)
            t32r = keepB = thr = keepD = None
            try:
                t32r = ttnn.repeat(t32, ttnn.Shape([1, 1, 1, L]))
                keepB = ttnn.logical_and(finite, ttnn.ge(sc, t32r))
                report("B ge(sc, repeat(t32))", T.down(keepB, R, L) != 0, keep_ref)
            except RuntimeError as e:
                print(f"  B raised {str(e).splitlines()[-1][:200]}", flush=True)
            th = T.shard(mesh, kth.reshape(nd, 1, R, 1), ttnn.float32)
            keepC = ttnn.logical_and(finite, ttnn.ge(sc, th))
            report("C ge(sc, torch tau [R,1])", T.down(keepC, R, L) != 0, keep_ref)
            try:
                thr = ttnn.repeat(th, ttnn.Shape([1, 1, 1, L]))
                keepD = ttnn.logical_and(finite, ttnn.ge(sc, thr))
                report("D ge(sc, repeat(torch tau))", T.down(keepD, R, L) != 0, keep_ref)
                thr_h = T.down(thr, R, L).float()
                print(f"  repeat(torch tau) read back bit-equal: "
                      f"{bool((thr_h.view(torch.int32) == kth[:, None].expand(-1, L).contiguous().view(torch.int32)).all())}",
                      flush=True)
            except RuntimeError as e:
                print(f"  D raised {str(e).splitlines()[-1][:200]}", flush=True)
            print(f"  sc read back bit-equal: "
                  f"{bool((T.down(sc, R, L).float().view(torch.int32) == x.view(torch.int32)).all())}", flush=True)
            if dA:
                fails.append(f"L={L} select differs {dA}")
            for t in (sc, finite, keepA, sc_b, idx, last, tau_b, out, t32, t32r, keepB, th, keepC, thr, keepD):
                if t is not None:
                    ttnn.deallocate(t)
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

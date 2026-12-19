"""Which op drops tau32's mantissa bits in sel32.select() (sel32_keep1: t32 = bitcast(slice(out uint32, col 0), fp32)
is bit-equal on 48 / 128 rows; the kernel's raw col 0 is exact)? Variants, each read back and compared bitwise with
the kernel's raw words: U slice(out) as uint32; F bitcast(slice(out)) (as select); G slice(bitcast(out)); H bitcast(out)
whole, col 0 on the host; I typecast-free: out allocated fp32 (raw words) then slice (fp32 data movement).
Run (snapjob, card lane): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_t32
"""
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as S
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import test_sel32 as T

TOPK = T.TOPK


def bits(t, R, X):
    """Device tensor -> int64 bit patterns [rows, X] (fp32 via a host view, no flush: torch reinterprets)."""
    parts = []
    for d in ttnn.get_device_tensors(t):
        h = ttnn.to_torch(d).reshape(R, -1)[:, :X]
        if h.dtype == torch.float32:
            h = h.contiguous().view(torch.int32)
        parts.append(h.to(torch.int64) & 0xFFFFFFFF)
    return torch.cat(parts, 0)


def main():
    mesh = CM.open_mesh()
    fails = []
    try:
        nd = mesh.shape[1]
        R, L = 64, 4128
        gen = torch.Generator().manual_seed(0)
        T.crafted(nd, R, 2080, gen)  # same stream as test_sel32 (its L=4128 rows)
        x = T.crafted(nd, R, L, gen)
        kth, _ = T.ref(x)
        kb = kth.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sc = T.shard(mesh, x.reshape(nd, 1, R, L), ttnn.float32)
        sc_b = ttnn.typecast(sc, ttnn.bfloat16)
        idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc_b, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
        last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
        last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
        last = ttnn.typecast(ttnn.minimum(last, float(L - 1)), ttnn.uint32)
        tau_b = ttnn.gather(sc_b, -1, last)
        out = S.tau32(sc, tau_b)
        raw = bits(out, R, 1)[:, 0]
        print(f"raw col 0 == torch tau32 bits: {int((raw == kb).sum())}/{len(kb)} (-inf / few-row rows differ by design: "
              f"{int(torch.isinf(kth).sum())} -inf)", flush=True)
        variants = {}
        try:
            variants["U slice uint32"] = ttnn.slice(out, [0, 0, 0, 0], [1, 1, R, 1])
            variants["F bitcast(slice)"] = ttnn.bitcast(ttnn.slice(out, [0, 0, 0, 0], [1, 1, R, 1]), ttnn.float32)
            variants["G slice(bitcast)"] = ttnn.slice(ttnn.bitcast(out, ttnn.float32), [0, 0, 0, 0], [1, 1, R, 1])
            variants["H bitcast whole"] = ttnn.bitcast(out, ttnn.float32)
            outf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh,
                                                  ttnn.DRAM_MEMORY_CONFIG)
            S.tau32(sc, tau_b, out=outf)
            variants["I fp32 out, raw"] = outf
            variants["J fp32 out, slice"] = ttnn.slice(outf, [0, 0, 0, 0], [1, 1, R, 1])
        except RuntimeError as e:
            print(f"variant raised {str(e).splitlines()[-1][:200]}", flush=True)
        for name, t in variants.items():
            b = bits(t, R, 1)[:, 0]
            eq = int((b == raw).sum())
            print(f"{name}: bit-equal to the raw word {eq}/{len(raw)}; first diff "
                  f"{[(hex(int(raw[i])), hex(int(b[i]))) for i in (b != raw).nonzero().flatten()[:2].tolist()]}",
                  flush=True)
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

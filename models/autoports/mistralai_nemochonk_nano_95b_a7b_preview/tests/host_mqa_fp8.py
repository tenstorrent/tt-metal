"""Host check (no device): the decode stage's fp8 indexer qdq (tt/mqa/kernels/mqa_fp8.h, integer code on the
data-movement RISCs) bit-exact vs the torch reference tt/mqa/fp8idx.qdq_rows (= reference fp8_qdq_groups 128).

python tests/host_mqa_fp8.py   (compiles a small driver with g++ in a temp dir)
Rows: random normal fp32 at several magnitudes, bf16-rounded rows (the kI path), rows with exact e4m3 ties and
subnormal-range ties, amax at the 1.75 mantissa boundary, tiny amax (the 1e-10 floor), all-zero rows, signed zeros.
"""
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HDR = os.path.join(HERE, "..", "tt", "mqa", "kernels", "mqa_fp8.h")

DRIVER = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include "mqa_fp8.h"
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb");
    FILE* g = fopen(argv[2], "wb");
    std::vector<uint32_t> row(128);
    while (fread(row.data(), 4, 128, f) == 128) {
        uint32_t amax = 0;
        for (uint32_t v : row) { uint32_t a = v & 0x7FFFFFFFu; if (a > amax) amax = a; }
        const int32_t se = mqa_fp8::scale_exp(amax);
        for (uint32_t& v : row) v = mqa_fp8::qdq(v, se);
        fwrite(row.data(), 4, 128, g);
    }
    fclose(f); fclose(g);
    return 0;
}
"""


def rows():
    gen = torch.Generator().manual_seed(5)
    out = []
    for scale in (1e-6, 1e-3, 0.05, 1.0, 3.0, 40.0, 1e4):
        out.append(torch.randn(4000, 128, generator=gen) * scale)
    x = torch.randn(4000, 128, generator=gen) * 2
    out.append(x.bfloat16().float())  # kI path: bf16 inputs
    # heavy tails: most values far below amax (subnormal range of y)
    t = torch.randn(4000, 128, generator=gen) * torch.exp(torch.randn(4000, 128, generator=gen) * 4)
    out.append(t)
    # exact ties: amax pinned to 448 * 2^k so s = 2^k, values at e4m3 midpoints (normal and subnormal)
    k = torch.randint(-20, 20, (4000, 1), generator=gen).float()
    s = torch.exp2(k)
    grid = torch.randint(0, 2**4, (4000, 128), generator=gen).float()
    e = torch.randint(-9, 8, (4000, 128), generator=gen).float()
    mid = (grid + 0.5) * torch.exp2(torch.clamp(e - 3, min=-10))  # half-steps of the 3-bit (or 2^-9) grid
    mid = mid * torch.where(torch.rand(4000, 128, generator=gen) < 0.5, -1.0, 1.0)
    mid = torch.clamp(mid, -440, 440)
    mid[:, 0] = 448.0
    out.append(mid * s)
    # amax mantissa around 1.75 (scale boundary)
    b = torch.randn(4000, 128, generator=gen) * 0.1
    m = 1.75 + torch.randint(-3, 4, (4000, 1), generator=gen).float() * 2**-23
    b[:, 0] = m[:, 0] * torch.exp2(torch.randint(-30, 30, (4000,), generator=gen).float())
    out.append(b)
    # tiny groups (floor), zeros, signed zeros
    out.append(torch.randn(500, 128, generator=gen) * 1e-12)
    z = torch.zeros(10, 128)
    z[1::2] = -0.0
    out.append(z)
    return torch.cat(out)


def main():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, *[".."] * 4)))
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.model import fp8_qdq_groups

    x = rows().float().contiguous()
    with tempfile.TemporaryDirectory() as d:
        src, exe = os.path.join(d, "drv.cpp"), os.path.join(d, "drv")
        open(src, "w").write(DRIVER)
        subprocess.run(["g++", "-O2", "-std=c++17", "-I", os.path.dirname(HDR), src, "-o", exe], check=True)
        fi, fo = os.path.join(d, "in.bin"), os.path.join(d, "out.bin")
        x.numpy().tofile(fi)
        subprocess.run([exe, fi, fo], check=True)
        import numpy as np

        dev = torch.from_numpy(np.fromfile(fo, dtype=np.float32).reshape(x.shape))
    ref = fp8_qdq_groups(x, 128, floor=1e-10)
    bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
    # the reference's scale is ceil of an fp32 log2 of an fp32 quotient: when amax's mantissa lies just above 1.75
    # (within ~|e - 8| 2^-24) that log2 rounds to the integer and the scale comes out half the exact one. The device
    # (and qdq_rows_tt) use the exact ceil; such rows are compared against fp8_qdq_groups with the exact scale and
    # counted separately (REFLOG2 line)
    amax = x.abs().amax(-1).double().clamp_min(float(torch.tensor(1e-10, dtype=torch.float32)))
    s_exact = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).float()
    s_ref = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-10) / 448.0)))
    edge = s_exact != s_ref
    q = (x / s_exact[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s_exact[:, None]
    ref = torch.where(edge[:, None], q, ref)
    print(f"HOSTFP8 REFLOG2 rows where the reference's fp32 log2 rounds the scale off the exact ceil: "
          f"{int(edge.sum())} of {x.shape[0]} (all in the crafted 1.75-boundary set: "
          f"{bool((edge.nonzero().flatten() >= 40000).all() and (edge.nonzero().flatten() < 44000).all())})")
    # signed zero: compare values (+0 / -0 both fine for the scores), everything else bit-exact
    diff = (bits(dev) != bits(ref)) & ~((dev == 0) & (ref == 0))
    n = int(diff.sum())
    print(f"HOSTFP8 rows {x.shape[0]} values {x.numel()}: mismatches {n}", flush=True)
    if n:
        idx = diff.nonzero()[:10]
        for r, c in idx.tolist():
            print(f"  row {r} col {c}: x {x[r, c].item()!r} dev {dev[r, c].item()!r} ref {ref[r, c].item()!r}")
    exact_bf16 = bool((dev.bfloat16().float() == dev).all())
    print(f"HOSTFP8 outputs exact in bf16: {exact_bf16}")
    print("HOSTFP8", "PASS" if n == 0 and exact_bf16 else "FAIL")
    sys.exit(0 if n == 0 and exact_bf16 else 1)


if __name__ == "__main__":
    main()

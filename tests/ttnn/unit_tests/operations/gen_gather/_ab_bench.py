# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4 A/B: gen_gather vs stock ttnn.gather, device kernel time per call, same session.

    scripts/run_safe_pytest.sh --profile --no-py-zones tests/ttnn/unit_tests/operations/gen_gather/_ab_bench.py
    python3 tests/ttnn/unit_tests/operations/gen_gather/_ab_bench.py <ops_perf_results.csv>

Each case runs N launches of gen_gather then N of stock, each block opened by a signpost
"<case>|<impl>"; the parser sums every device program between two signposts per launch (stock may
launch several programs per call) and reports the median per launch. Measurement only.
"""

import sys

N = 11

CASES = {
    # name: (x_shape, idx_shape, dim, layout, dtype, index dtype)
    "c1_bf16": ((1, 1, 32, 2048), (1, 1, 32, 64), -1, "TILE", "bfloat16", "uint32"),
    "c2_bf16": ((1, 1, 32, 32768), (1, 1, 32, 128), -1, "TILE", "bfloat16", "uint32"),
    "c3_fp32": ((1, 1, 1024, 256), (1, 1, 1024, 256), -1, "TILE", "float32", "uint32"),
    "c3_bf16": ((1, 1, 1024, 256), (1, 1, 1024, 256), -1, "TILE", "bfloat16", "uint32"),
    "r3_lastdim_u16": ((32, 64, 128), (32, 64, 128), -1, "TILE", "bfloat16", "uint16"),
    "r3_lastdim_half_u16": ((64, 128, 256), (64, 128, 128), -1, "TILE", "bfloat16", "uint16"),
    "r4_h1_u16": ((1, 2048, 1, 64), (1, 2048, 1, 32), -1, "TILE", "bfloat16", "uint16"),
    "long_151936_u32": ((1, 151936), (1, 151936), -1, "TILE", "bfloat16", "uint32"),
    "r3_dimH_u16": ((64, 128, 256), (64, 128, 128), 1, "TILE", "bfloat16", "uint16"),
    "r3_dimB_u16": ((64, 128, 256), (64, 128, 128), 0, "TILE", "bfloat16", "uint16"),
    "r3_rm_lastdim_u16": ((64, 128, 256), (64, 128, 128), -1, "ROW_MAJOR", "bfloat16", "uint16"),
    "r3_rm_dimH_u16": ((64, 128, 256), (64, 128, 128), 1, "ROW_MAJOR", "bfloat16", "uint16"),
    "r5_dim2_u16": ((1, 2, 128, 1, 768), (1, 2, 8, 1, 768), 2, "TILE", "bfloat16", "uint16"),
}


def _run_case(device, name):
    import torch
    import ttnn
    from tracy import signpost

    from ttnn.operations.gen_gather import gen_gather

    xs, ks, dim, layout, dtype, idt = CASES[name]
    layout = getattr(ttnn, f"{layout}_LAYOUT")
    dtype, idt = getattr(ttnn, dtype), getattr(ttnn, idt)
    x = ttnn.from_torch(torch.randn(xs), dtype=dtype, layout=layout, device=device)
    idx = ttnn.from_torch(torch.randint(0, xs[dim], ks, dtype=torch.int32), dtype=idt, layout=layout, device=device)
    stock = getattr(ttnn.gather, "_stock", ttnn.gather)
    for impl, fn in (("g6", lambda: gen_gather(x, dim, idx)), ("stock", lambda: stock(x, dim, index=idx))):
        fn()  # compile outside the measured block
        ttnn.synchronize_device(device)
        for _ in range(N):
            signpost(f"{name}|{impl}")
            out = fn()
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)


try:
    import pytest

    @pytest.mark.parametrize("name", list(CASES))
    def test_ab(device, name):
        _run_case(device, name)

except ImportError:  # parser-only use
    pass


def parse(csv_path):
    import csv
    import statistics

    rows = list(csv.DictReader(open(csv_path)))
    per = {}
    current = None
    for r in rows:
        if r.get("OP TYPE") == "signpost":
            current = r["OP CODE"]
            per.setdefault(current, []).append(0.0)
            continue
        if current is None:
            continue
        ns = r.get("DEVICE KERNEL DURATION [ns]") or ""
        if ns.strip():
            per[current][-1] += float(ns)
    names = []
    for key in per:
        name = key.split("|")[0]
        if name not in names:
            names.append(name)
    print(f"{'case':24s} {'g6 us':>9s} {'stock us':>9s} {'g6/stock':>9s}")
    for name in names:
        g6 = statistics.median(per.get(f"{name}|g6", [float("nan")])) / 1000
        st = statistics.median(per.get(f"{name}|stock", [float("nan")])) / 1000
        print(f"{name:24s} {g6:9.1f} {st:9.1f} {g6 / st if st else float('nan'):9.2f}")


if __name__ == "__main__":
    parse(sys.argv[1])

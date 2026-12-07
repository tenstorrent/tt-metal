"""Parse the ops_perf_results CSV of _ab_stock_bench.py: per case, N GenericOp rows (g6_ones), then
the stock rows up to the next GenericOp block. Prints median device kernel ns per call."""
import csv, statistics, sys

NAMES = [
    "c1_bf16_tile_dram",
    "c2_bf16_tile_dram",
    "c3_fp32_tile_dram",
    "c4_u32_rm_dram",
    "bf16_tile_l1",
    "bfp8_tile_dram",
    "bfp4_tile_l1",
    "bf16_rm_dram_1024",
    "u8_rm_l1_1024",
    "i32_tile_dram_1024",
    "bf16_tile_l1_hs_64c",
    "bf16_tile_dram_ws_8b",
]
N = 11
rows = list(csv.DictReader(open(sys.argv[1])))
seq = [(r["OP CODE"], float(r["DEVICE KERNEL DURATION [ns]"] or 0)) for r in rows]
i = 0
print(f"{'case':24s} {'op ns':>9s} {'stock ns':>9s} {'stock progs/call':>16s} {'op/stock':>8s}  stock op codes")
for name in NAMES:
    op = []
    while i < len(seq) and "Generic" in seq[i][0] and len(op) < N:
        op.append(seq[i][1])
        i += 1
    st = []
    while i < len(seq) and "Generic" not in seq[i][0]:
        st.append(seq[i])
        i += 1
    k = len(st) // N if st else 0
    per_call = [sum(d for _, d in st[j * k : (j + 1) * k]) for j in range(N)] if k else []
    om = statistics.median(op)
    sm = statistics.median(per_call) if per_call else float("nan")
    codes = sorted({c for c, _ in st})
    print(f"{name:24s} {om:9.0f} {sm:9.0f} {k:16d} {om / sm if per_call else float('nan'):8.2f}  {codes}")

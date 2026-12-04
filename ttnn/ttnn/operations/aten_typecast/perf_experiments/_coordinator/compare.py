"""Compare DEVICE KERNEL DURATION per tournament case across report dirs: compare.py label=tag [label=tag ...]"""
import csv, glob, sys

names = (
    "GRID f32>bf16|GRID bf16>f32|1x128x1024 f32>bf16|1x128x3072 bf16>f32|64x4096 f32>f32|GRID f32>i32|"
    "GRID bf16>i32|GRID i32>f32|GRID i32>bf16|3x50x200 i32>bf16|GRID i32>i16|GRID i16>i8|GRID i8>u8|GRID u8>i8|"
    "GRID i64>bool|GRID bool>f32|GRID bf16>i64|GRID i64>i32|GRID f32>f8|GRID bf16>f8|GRID i32>f8|GRID f8>f32|"
    "1x128x3072 f32>bf16|1x128x1024 bf16>f32|"
    "g GRID f32>i8|g GRID bf16>u8|g 2048^2 f32>bf16|g 2048^2 bf16>i32|g 2048^2 f32>f8|g 2048^2 i32>bf16|"
    "g 2048^2 bf16>f32|g 3072 f32>bf16 L1out|g 3072 bf16>f8 L1out|g 3x50x200 bf16>f8"
).split("|")
cols = []
for a in sys.argv[1:]:
    lab, tag = a.split("=")
    f = glob.glob(f"generated/profiler/reports/{tag}/ops_perf_results_*.csv")[0]
    rows = [x for x in csv.DictReader(open(f)) if "GenericOp" in x["OP CODE"]]
    cols.append((lab, [int(x["DEVICE KERNEL DURATION [ns]"]) for x in rows]))
print(f"{'case':24s}" + "".join(f"{l:>9s}" for l, _ in cols) + "   Δlast/first")
for i, n in enumerate(names):
    v = [c[i] if i < len(c) else 0 for _, c in cols]
    print(f"{i:2d} {n:21s}" + "".join(f"{x:9d}" for x in v) + f"   {100*(v[-1]-v[0])/v[0]:+6.1f}%")

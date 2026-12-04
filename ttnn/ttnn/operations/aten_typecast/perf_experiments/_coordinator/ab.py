"""Median-of-N A/B per tournament case: ab.py A=tag,tag,... B=tag,tag,..."""
import csv, glob, statistics, sys

src = open(__file__.replace("ab.py", "compare.py")).read()
names = eval(src.split("names = ")[1].split("\ncols")[0])


def load(tag):
    f = glob.glob(f"generated/profiler/reports/{tag}/ops_perf_results_*.csv")[0]
    return [int(x["DEVICE KERNEL DURATION [ns]"]) for x in csv.DictReader(open(f)) if "GenericOp" in x["OP CODE"]]


sets = dict(a.split("=") for a in sys.argv[1:])
a = [load(t) for t in sets["A"].split(",")]
b = [load(t) for t in sets["B"].split(",")]
print(f"{'case':26s} {'A runs':>20s} {'B runs':>20s} {'A med':>7s} {'B med':>7s}  delta")
for i, n in enumerate(names):
    ao = [r[i] for r in a]
    bo = [r[i] for r in b]
    ma, mb = statistics.median(ao), statistics.median(bo)
    print(f"{i:2d} {n:23s} {str(ao):>20s} {str(bo):>20s} {ma:7.0f} {mb:7.0f}  {100*(mb-ma)/ma:+6.1f}%")

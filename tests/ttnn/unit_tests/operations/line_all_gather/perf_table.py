import json, sys, glob, os
from eval.golden_tests.line_all_gather.feature_spec import LOOSE_CASES


def load(d):
    out = {}
    for f in glob.glob(f"{d}/*.json"):
        j = json.load(open(f))
        s = j["summary"]
        out[os.path.basename(f)[:-5]] = (s["fastest"]["mean"], s["slowest"]["mean"], j.get("dispatch"))
    return out


base = load(sys.argv[1])
cand = load(sys.argv[2]) if len(sys.argv) > 2 else {}
sol = {}
for c in LOOSE_CASES:
    k = "x".join(map(str, c["inputs"][0]))
    sol[k] = (c["extras"]["sol_ns_blackhole_galaxy"], c["extras"]["sol_ns_blackhole_galaxy_measured_links"])
print(f"{'case':38s} {'stock_f':>9s} {'op_f':>9s} {'op_s':>9s} {'op/stock':>8s} {'op/SOL50':>8s} {'op/SOL24':>8s}")
for k in sorted(base):
    sh = k.split("-")[0]
    dt = [p for p in k.split("-") if p.startswith("dtype")][0][6:]
    dm = [p for p in k.split("-") if p.startswith("dim")][0]
    b = base[k][0]
    c = cand.get(k, (float("nan"),) * 2)
    s50, s24 = sol.get(sh, (1, 1))
    print(
        f"{sh+' '+dt+' '+dm:38s} {b:9.1f} {c[0]:9.1f} {c[1]:9.1f} {c[0]/b:8.2f} {c[0]*1e3/s50:8.2f} {c[0]*1e3/s24:8.2f}"
    )

# serve-spec corruption repro (D-770): per-variant first divergence vs the AR reference, AL, repetition, verdict, and the H2 env diff.  Host only.
# usage: python -I serve_spec_repro_cmp_v1.py <OUT> <spec json> [<served server.log with the 'levers on' banner>]
import json
import os
import re
import sys

OUT, SPEC = sys.argv[1], sys.argv[2]
SRV = sys.argv[3] if len(sys.argv) > 3 else None
VARS = os.environ.get("VARS", "A B C D").split()


def reqs(p):
    if not os.path.exists(p):
        return None
    r = [json.loads(l) for l in open(p) if '"ev": "request"' in l]
    return sorted(r, key=lambda x: x["lane"]) or None


def first_div(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)


def rep(ids, n=4):  # fraction of 4-grams that already occurred: a looping / garbled output scores high
    g = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 0.0 if not g else 1 - len(set(g)) / len(g)


ar = reqs(f"{OUT}/req/ar_A.jsonl")
print("variant  lane  first_div_vs_AR  AL     rep4   n_out")
first_fail = None
for v in VARS:
    sp = reqs(f"{OUT}/req/spec_{v}.jsonl")
    if sp is None:
        print(f"{v}        (not run)")
        continue
    bad = False
    als = []
    for r in sp:
        ref = ar[r["lane"]]["out_ids"] if ar else []
        d = first_div(r["out_ids"], ref) if ar else None
        al = r.get("al")
        als.append(al or 0)
        rp = rep(r["out_ids"])
        print(f"{v}        {r['lane']}     {'-' if d is None else d:<15} {al}  {rp:.2f}   {len(r['out_ids'])}")
        if (al or 0) > 6 and ((d is not None and d < 8) or rp > 0.5):
            bad = True
    mal = sum(als) / len(als)
    print(f"{v}        mean AL {mal:.2f}  -> {'CORRUPT (AL>6 with early divergence/looping)' if bad else 'ok'}")
    if bad and first_fail is None:
        first_fail = v
print("VERDICT: first failing variant =", first_fail or "none (no variant reproduces AL>6 + early divergence/looping)")

# H2: the spec json's worker env vs what a cell of variant D (pre-python env + 'levers on' banner) sees, and vs the served server.log banner
s = json.load(open(SPEC))["device_model_spec"]["env_vars"]
sq = {k: v for k, v in s.items() if k.startswith("QWEN4_")}


def banner(path):
    for l in open(path, errors="replace"):
        if l.startswith("levers on"):
            return dict(t.split("=", 1) for t in re.findall(r"QWEN4_[A-Z0-9_]+=\S+", l.split("[")[0]))
    return None


def cmp(tag, got):
    diff = {k: (sq.get(k), got.get(k)) for k in sorted(set(sq) | set(got)) if sq.get(k) != got.get(k)}
    return diff


print("\nH2 banner vs spec (levers only; spec value, banner value):")
for tag, path in (("cell D", f"{OUT}/log/spec_D.log"), ("served", SRV)):
    if path and os.path.exists(path):
        b = banner(path)
        if b is None:
            print(f"  {tag}: no banner in {path}")
            continue
        d = {k: (sq.get(k), b[k]) for k in b if sq.get(k) != b[k]}
        print(f"  {tag}: {len(b)} lever lines; differing vs spec: {d}")
envf = f"{OUT}/env_D.txt"
if os.path.exists(envf):
    e = dict(l.rstrip("\n").split("=", 1) for l in open(envf) if "=" in l)
    only_spec = sorted(k for k in sq if k not in e)
    print(
        "  H2 env (cell D pre-python) vs spec: spec-only",
        only_spec,
        "; cell-only",
        sorted(k for k in e if k not in sq),
        "; value diffs",
        {k: (sq[k], e[k]) for k in sq if k in e and sq[k] != e[k]},
    )

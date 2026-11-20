"""t716: judge the control-vs-cap A/B of one blx06 job. Usage: compare716.py <out_t716_KEY> <out_base>.

Exit 0: bit-identical and past the stop checks. 3: a stop check fails. 2: the job's records are incomplete.
Stop checks (task #716): saving under 0.05 s per clip, any video or audio sha256 differing, or mean wall_s
worse with the fix.
"""
import json
import statistics as st
import sys
from pathlib import Path

out, base = Path(sys.argv[1]), Path(sys.argv[2])
gens = [json.loads(p.read_text()) for p in sorted(out.glob("gen_*.json"))]
by = {}
for g in gens:
    if g["mode"] in "cf":
        by.setdefault((g["shape"], g["seed"]), {})[g["mode"]] = g
pairs = {k: v for k, v in sorted(by.items()) if len(v) == 2}
print(f"records: {len(gens)} gens, {len(pairs)} complete (shape, seed) pairs, {len(by) - len(pairs)} unpaired")
if (out / "summary.json").exists():
    s = json.loads((out / "summary.json").read_text())
    h = s["host"]
    print(f"host: {len(h['cpus_allowed'])} CPUs allowed of {h['cpu_count']}, torch threads {h['torch_threads']} "
          f"(conftest had set {h['conftest_torch_threads']}), omp env {h['omp_env']}, stopped={s['stopped']}")
if len(pairs) < 8:
    print("VERDICT: INCOMPLETE (fewer than 8 pairs)")
    sys.exit(2)

# 1. bit-identity: control against fix on every pair, and both against t701's out_base where it has the pair
diff = [k for k, v in pairs.items() if any(v["c"][f] != v["f"][f] for f in ("video_sha256", "audio_sha256"))]
ref_n, ref_diff = 0, []
for (shape, seed), v in pairs.items():
    p = base / f"gen_{shape.lower()}{seed}.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text())
    ref_n += 1
    if any(v[m][f] != r[f] for m in "cf" for f in ("video_sha256", "audio_sha256")):
        ref_diff.append((shape, seed))
bitid = not diff and not ref_diff and ref_n >= 4
print(f"bit-identity: control vs fix differ on {len(diff)} of {len(pairs)} pairs {diff}; "
      f"vs out_base: {ref_n} pairs compared (need a0 a1 a2 b2), {len(ref_diff)} differ {ref_diff}")

# 2. the modes really differed, and every request rebuilt the preamble
for m, name in (("c", "control"), ("f", "fix")):
    gs = [v[m] for v in pairs.values()]
    print(f"{name}: torch threads in the call {sorted({g['sched']['torch_threads_in_call'] for g in gs})}, "
          f"grad on in the call {sorted({g['sched']['grad_in_call'] for g in gs})}, "
          f"threads after the call {sorted({g['torch_threads_after'] for g in gs})}, "
          f"rung_rebuilt {sorted({g['rung_rebuilt'] for g in gs})}, index_rebuilt {sorted({g['index_rebuilt'] for g in gs})}")


def col(m, f):
    return [f(v[m]) for v in pairs.values()]


def row(label, f, unit="s"):
    c, x = col("c", f), col("f", f)
    d = [a - b for a, b in zip(c, x)]
    se = st.stdev(d) / len(d) ** 0.5
    print(f"{label:<22} control mean {st.mean(c):8.4f} median {st.median(c):8.4f} min {min(c):8.4f} max {max(c):8.4f} | "
          f"fix mean {st.mean(x):8.4f} median {st.median(x):8.4f} min {min(x):8.4f} max {max(x):8.4f} | "
          f"control-fix {st.mean(d):+.4f} +-{se:.4f} {unit} (median {st.median(d):+.4f}, fix lower on {sum(v > 0 for v in d)}/{len(d)})")
    return st.mean(c), st.mean(x), st.mean(d), se


print(f"per mode, n={len(pairs)} clips each (paired by shape and seed):")
_, _, save_pre, se_pre = row("preamble_s", lambda g: g["preamble_s"])
wall_c, wall_f, save_wall, se_wall = row("wall_s", lambda g: g["wall_s"])
for sec in sorted(next(iter(pairs.values()))["c"]["sections"]):
    row(f"section {sec}", lambda g, sec=sec: g["sections"][sec])
row("step 1 (has preamble)", lambda g: g["steps"][0])
row("steps 2..n mean", lambda g: st.mean(g["steps"][1:]))
row("sched wait_ms", lambda g: g["sched"]["wait_ms"], "ms")
row("sched max_wait_ms", lambda g: g["sched"]["max_wait_ms"], "ms")
row("sched run_ms", lambda g: g["sched"]["run_ms"], "ms")
row("threads that ran", lambda g: g["sched"]["threads_ran"], "")
row("machine busy jiffies", lambda g: g["sched"]["machine_busy_jiffies"], "")
row("load (1 min) before", lambda g: float(g["sched"]["loadavg_before"].split()[0]), "")
stamps = sorted({k for v in pairs.values() for m in "cf" for k in v[m]["stamps"]})
print("preamble stamps, mean seconds per clip (control, fix): " + ", ".join(
    f"{k} {st.mean(col('c', lambda g: g['stamps'].get(k, [0, 0])[1])):.4f}/{st.mean(col('f', lambda g: g['stamps'].get(k, [0, 0])[1])):.4f}"
    for k in stamps))

ok_save = save_pre >= 0.05
ok_wall = wall_f <= wall_c
print(f"stop checks: bit-identical {'PASS' if bitid else 'FAIL'}; preamble saving {save_pre:.4f} s per clip "
      f"({'PASS' if ok_save else 'FAIL'}, needs >= 0.05); mean wall_s fix {wall_f:.4f} vs control {wall_c:.4f} "
      f"({'PASS' if ok_wall else 'FAIL'}, fix must not be worse)")
ok = bitid and ok_save and ok_wall
print(f"VERDICT: {'PASS' if ok else 'STOP'} bitid={'yes' if bitid else 'no'} saving_preamble_s={save_pre:.4f}+-{se_pre:.4f} "
      f"saving_wall_s={save_wall:.4f}+-{se_wall:.4f} pairs={len(pairs)}")
sys.exit(0 if ok else 3)

# rows1932.py (task 1932, project host, no model): from the measure rows, (a) `windows`: per track the seconds where
# it speaks the line (the best run of heard words against the 11 words of the line), printed as arguments of
# own1932.py; (b) `table`: the table of the task (per seed: line 5.08-9.96 s, first 5 s, whole clip, without and with
# the codec, before and after the repair, level rows, the line's words, speech outside the line) and the ROWS line.
# Use: python3 rows1932.py windows|table [<data dir>]
import json, re, sys
from pathlib import Path
D = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/data/t1932")
LINE = "the quick delivery arrives on tuesday morning before the market opens".split()
norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())
def jl(p):
    p = Path(p)
    return {r["name"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}
def lcs(a, b):  # the matched index pairs of a longest common subsequence
    n, k = len(a), len(b)
    t = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(k - 1, -1, -1):
            t[i][j] = t[i + 1][j + 1] + 1 if a[i] == b[j] else max(t[i + 1][j], t[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < k:
        if a[i] == b[j]: out.append((i, j)); i += 1; j += 1
        elif t[i + 1][j] >= t[i][j + 1]: i += 1
        else: j += 1
    return out
def window(r):  # where the track speaks the line: words matched of 11, seconds, words heard outside
    wt = [(norm(w[0]), float(w[1]), float(w[2])) for w in r.get("word_times", []) if norm(w[0])]
    best = None
    for i in range(len(wt)):
        m = lcs([w[0] for w in wt[i:i + 14]], LINE)
        if m and (best is None or len(m) > len(best[1])): best = (i, m)
    if not best: return {"k": 0, "heard": len(wt)}
    i, m = best
    a, b = i + m[0][0], i + m[-1][0]
    t0, t1 = max(0.0, wt[a][1] - 0.2), min(float(r.get("dur_s", 10.125)), wt[b][2] + 0.2)
    out = [w for n, w in enumerate(wt) if n < a or n > b]
    return {"k": len(m), "t0": round(t0, 2), "t1": round(t1, 2), "heard": len(wt), "outside": len(out),
            "before": sum(1 for n in range(len(wt)) if n < a), "after": sum(1 for n in range(len(wt)) if n > b),
            "text": " ".join(w[0] for w in wt[a:b + 1])}
M, S, O, ST = jl(D / "meas/measures.jsonl"), jl(D / "meas/span.jsonl"), jl(D / "meas/own.jsonl"), jl(D / "stats.jsonl")
if sys.argv[1] == "windows":
    for n, r in M.items():
        w = window(r)
        if w["k"] >= 6 and n not in O: print(f"{n}.wav:{w['t0']}:{w['t1']}")
    sys.exit(0)
f = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
print("| track | line 5.08-9.96 s | first 5 s | whole clip | other voice, line | where it speaks the line | likeness there | words of 11 | words heard outside | LUFS | dB RMS | clipped of 648,000 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
order = (D / "clips/t1932/ORDER").read_text().split()
for n in sorted(order, key=lambda n: (re.sub(r".*-s(\d+)-.*", r"\1", n), n.startswith("tip"), n)):
    s, r, o, st = S.get(n, {}), M.get(n, {}), O.get(n, {}), ST.get(n, {})
    w = window(r) if r else {"k": 0}
    where = f"{w['t0']}-{w['t1']} s" if w.get("k", 0) >= 6 else "not found"
    outs = f"{w.get('outside', '')} ({w.get('before', 0)} before, {w.get('after', 0)} after)" if w.get("k", 0) >= 6 else f"{w.get('heard', '')} heard"
    print(f"| {n} | {f(s.get('sA_line'))} | {f(s.get('sA_first'))} | {f(s.get('sA_whole'))} | {f(s.get('sB_line'))} | {where} | {f(o.get('sA_own'))} | {w.get('k', 0)} | {outs} | {f(st.get('lufs'))} | {f(st.get('db_rms'))} | {f(st.get('clipped_full'))} |")
print()
for p in sorted((D / "box/out/a2/dump").glob("s*/meta.json")):
    m = json.loads(p.read_text())
    print("NOISE", p.parent.name, "same as task 1808:", m.get("noise_same_as_t1808"), "| target rows", m.get("target_audio_rows"),
          "| cond rows", m.get("cond_audio_rows"), "| kinds", m.get("reference_kinds"), "| t_shard", m.get("audio_t_shard"), "| errors", m.get("errors"))
t = [S.get(f"tip-a2-s{s}-dec", {}).get("sA_line") for s in (42, 43, 44)]
if all(v is not None for v in t):
    d = 0.557 - t[0]
    print(f"ROWS flash voice vs authors, tip: authors 0.557 | ours {t[0]:.3f} ({t[1]:.3f}, {t[2]:.3f}) | " +
          ("within 0.03: equal" if abs(d) <= 0.03 else ("still lower: next candidate the Flash audio velocity at forward 1, PCC 0.993681, the known audio drift of task 1843" if d > 0 else f"higher by {-d:.3f}")))

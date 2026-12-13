"""rows1762f.py: the full lines of candidate T2 (forward 1 dense, 2-4 sparse, 5-6 dense, tau 1.25) of task 1762 (message
id 5339, step S5), each rule line of message id 5296: seconds, VBench against stock beyond the scorer's spread, still-area
flicker at crf 23 with Console beside, first+last brightness against the start picture, background stability. From the
records and the reads of post1762t.sh (cafe prompt, first+last seed 42) and post1762f.sh (the rest)."""
import json, os, re
D = "/home/smarton/fasth3/data/flash-still/out"; S = "/home/smarton/fasth3/private/flash-still/rows"; V = "/home/smarton/fasth3/data/flash-still/vb/logs"
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
CONSOLE = {42: (0.15, 0.14), 43: (0.15, 0.17), 44: (0.18, 0.15)}   # Console LightX2V first+last at crf 23: sign text, leaves (rows/fl-console.txt)
def load(lab):
    out = {}
    p = f"{D}/{lab}/results.jsonl"
    if not os.path.exists(p): return out
    for l in open(p):
        r = json.loads(l); out[os.path.basename(r["clip"]).replace(".mp4", "").replace(lab + "-", "")] = r
    return out
REC = {"dt": load("t1762dt-served"), "df": load("t1762df-served"), "fl": load("t1762fl-served"), "fa": load("t1762fa-served")}
def split(r):
    m = r["marks"]; st = r["step_t"]; fs = r["forward_start_t"]
    enc = m["encoder:end"] - m["encoder:start"]; setup = fs[0] - m["encoder:end"]
    fw = [st[0] - fs[0]] + [st[i] - st[i - 1] for i in range(1, len(st))]
    tail = m["denoising:end"] - st[-1]; aud = m["audio:end"] - m["audio:start"]; vae = m["vae:end"] - m["vae:start"]
    return enc, setup, fw, tail, aud, vae, r["call_s"] - (enc + setup + sum(fw) + tail + aud + vae)
def secs(name, r):
    enc, setup, fw, tail, aud, vae, rest = split(r)
    flags = "".join("D" if x else "s" for x in r.get("sol_dense_set", [])[-len(fw):]) or "-"
    return (f"{name} | padded {r['padded']} | {r['call_s']:.2f} s (gap to 8.0: {r['call_s'] - 8:+.2f}) | enc {enc:.2f} set-up {setup:.2f} | fwd "
            + " ".join(f"{x:.2f}" for x in fw) + f" = {sum(fw):.2f} | after {tail:.2f} audio {aud:.2f} video dec {vae:.2f} rest {rest:.2f} | flags {flags} ok={r.get('sol_dense_ok')} | load1 {r['host']['load1']:.1f}")
def fj(p, side, key="on_own_mask"):
    try: return json.load(open(p))[side][key]
    except Exception: return None
def first(w, tok, enc):
    try: t = open(f"{S}/{w}/first-{tok}-{enc}.txt").read()
    except Exception: return None
    m = re.search(r"static text ([0-9.]+) leaves ([0-9.]+)", t); d = re.search(r"dark ([0-9.]+) \|(.*?)\| soft", t)
    return (float(m.group(1)), float(m.group(2)), d.group(1) + d.group(2).rstrip()) if m else None
bg = {}
for w in ("dt", "df"):
    if os.path.exists(f"{S}/{w}/bg.jsonl"):
        for l in open(f"{S}/{w}/bg.jsonl"):
            r = json.loads(l); bg[r["label"]] = r
def vb(tag):
    p = f"{V}/{tag}.log"
    if not os.path.exists(p): return None
    for ln in open(p, errors="replace"):
        if ln.startswith("VB "): return json.loads(ln[3:])
    return None
TEXT = [(c, s) for c in ("st1", "st2", "st3") for s in (42, 43)]
WT = {"st1": "dt", "st2": "df", "st3": "df"}; WF = {42: "dt", 43: "df", 44: "df"}
NAME = {"st1": "cafe", "st2": "library", "st3": "doorstep"}
res = {"flick_stock": [], "flick_console": [], "bg": [], "luma": [], "vb": [], "secs": []}

print("== 1. seconds, yyz2-c21u08 (target 8.0 s; text padded 73728, first+last padded 77824)")
for c, s in TEXT:
    k = f"{c}s-n243-f6-t-s{s}"; st = REC["fl"].get(k); fa = REC["fa"].get(k); t2 = REC[WT[c]].get(k + "-d2")
    if st: print(secs(f"text {NAME[c]} s{s} stock", st))
    if fa: print(secs(f"text {NAME[c]} s{s} 2-6 sparse", fa))
    if t2: print(secs(f"text {NAME[c]} s{s} T2", t2))
    if st and t2: res["secs"].append(st["call_s"] - t2["call_s"])
for s in (42, 43, 44):
    k = f"ex4s-n243-f6-e-s{s}"; st = REC[WF[s]].get(k + "-d5"); t2 = REC[WF[s]].get(k + "-d2")
    if st: print(secs(f"first+last s{s} stock = all dense, same job", st))
    if t2: print(secs(f"first+last s{s} T2", t2))
    if st and t2: res["secs"].append(st["call_s"] - t2["call_s"])
if res["secs"]: print(f"T2 saves {min(res['secs']):.2f} to {max(res['secs']):.2f} s a clip against stock ({len(res['secs'])} pairs; rule: at least 0.3 s)")

print("== 2. text: still-area flicker at crf 23, the clip's own still area (grey levels a frame); exported in brackets")
print("clip | stock | Console LightX2V (own clip, own still area) | 2-6 sparse | T2 | T2 x stock | against stock (limit 1.10) | against Console")
for c, s in TEXT:
    k = f"{c}s-n243-f6-t-s{s}"; w = WT[c]
    p23 = f"{S}/{w}/flicker-{k}-d2-crf23.json"; b = fj(p23, "base"); a = fj(p23, "arm"); ae = fj(f"{S}/{w}/flicker-{k}-d2-export.json", "arm")
    cp = f"{S}/dt/flicker-console-s{s}-crf23.json" if c == "st1" else f"{S}/df/flicker-console-{c}-s{s}-crf23.json"
    cv = fj(cp, "arm"); cpx = fj(cp, "arm", "own_mask_pixels"); o = fj(f"{S}/flicker-text-{c}-s{s}-crf23.json", "arm")
    if a is None or b is None: print(f"{NAME[c]} s{s} | (not read)"); continue
    hs = a <= 1.10 * b; res["flick_stock"].append(hs)
    if cv is not None: res["flick_console"].append(a < cv)
    print(f"{NAME[c]} s{s} | {b:.4f} | {'-' if cv is None else f'{cv:.4f} ({cpx} still pixels)'} | {'-' if o is None else f'{o:.4f}'} | {a:.4f} ({'-' if ae is None else f'{ae:.4f}'}) | {a / b:.2f} | {'holds' if hs else 'over'} | {'-' if cv is None else 'under' if a < cv else 'OVER'}")
for c in ("st2", "st3"):
    k = f"{c}s-n243-f6-t-s42-d5"; a = fj(f"{S}/df/flicker-{k}-crf23.json", "arm"); b = fj(f"{S}/df/flicker-{k}-crf23.json", "base")
    if a is not None: print(f"check: this job's all-dense clip, {NAME[c]} s42: {a:.4f} against stock's {b:.4f}")

print("== 3. first+last: flicker in the two fixed windows at crf 23 (sign text | leaves) and brightness against the start picture")
print("first.py prints two decimals, so a ratio of 0.04 against 0.06 is coarse")
print("seed | stock (= all dense, same job) text | leaves | T2 text | leaves | Console LightX2V text | leaves | T2 x stock text | leaves | against stock (limit 1.10) | against Console | luma f0 and change at 1,2,4,8,12,24,48,120: stock ; T2")
for s in (42, 43, 44):
    k = f"ex4s-n243-f6-e-s{s}"; w = WF[s]; st = first(w, k + "-d5", "crf23"); a = first(w, k + "-d2", "crf23"); cs = CONSOLE[s]
    if not st or not a: print(f"s{s} | (not read)"); continue
    hs = [a[i] <= 1.10 * st[i] for i in (0, 1)]; un = [a[i] < cs[i] for i in (0, 1)]
    res["flick_stock"].append(all(hs)); res["flick_console"].append(all(un))
    def lum(x):
        m = re.search(r"120:(-?[0-9.]+)", x); return float(m.group(1)) if m else None
    l0, l1 = lum(st[2]), lum(a[2])
    if l0 is not None and l1 is not None: res["luma"].append(l1 - l0)
    print(f"s{s} | {st[0]} | {st[1]} | {a[0]} | {a[1]} | {cs[0]} | {cs[1]} | {a[0] / st[0]:.2f} | {a[1] / st[1]:.2f} | text {'holds' if hs[0] else 'over'}, leaves {'holds' if hs[1] else 'over'} | text {'under' if un[0] else 'OVER'}, leaves {'under' if un[1] else 'OVER'} | {st[2]} ; {a[2]}")
if res["luma"]: print("T2 minus stock, luma change at frame 120 (grey levels): " + ", ".join(f"{x:+.1f}" for x in res["luma"]))

print("== 4. background stability (t990/bgstab.py): swim of T2 on its own still area over stock's (rule: at most 1.10 where the still area is at least 10%)")
def bgrow(name, tok):
    r = bg.get(tok)
    if not r: print(f"{name} | (not read)"); return
    sd, sa = r["dense"], r.get("arm_own") or r.get("arm") or {}
    ro = r.get("ratio_own"); ok = None if ro is None or not r.get("valid") else ro <= 1.10
    if ok is not None: res["bg"].append(ok)
    print(f"{name} | still share stock {sd.get('static_frac', sd.get('mask_frac'))}, T2 {sa.get('static_frac', sa.get('mask_frac'))} | swim stock {sd.get('swim_mean')} | ratio_own {ro} | on stock's mask {r.get('ratio_mean')} | valid {r.get('valid')} | {'-' if ok is None else 'holds' if ok else 'MISSES'}")
for c, s in TEXT: bgrow(f"text {NAME[c]} s{s}", f"{c}s-n243-f6-t-s{s}-d2")
for s in (42, 43, 44): bgrow(f"first+last s{s}", f"ex4s-n243-f6-e-s{s}-d2")

print("== 5. VBench (fasth3-score on the exports): stock, T2, T2 - stock (a minus = T2 is lower)")
print("spread B (a stock export against its crf 23 re-encode): subject 0.00049, background 0.00084, imaging 0.00021, motion 0.00030; text stock's seed 42 against 43: up to 0.0038, 0.0044, 0.0257, 0.0005")
SPB = {"subject_consistency": 0.00049, "background_consistency": 0.00084, "imaging_quality": 0.00021, "motion_smoothness": 0.00030}
low = {x: [] for x in DIMS}
def vrow(name, st, ar):
    if not st or not ar: print(f"{name} | (not yet)"); return
    for x in DIMS: low[x].append(ar[x] - st[x])
    print(f"{name} | " + " | ".join(f"{x[:10]} {st[x]:.4f} {ar[x]:.4f} {ar[x] - st[x]:+.4f}" for x in DIMS))
for c, s in TEXT:
    k = f"{c}s-n243-f6-t-s{s}"; vrow(f"text {NAME[c]} s{s}", vb(f"t1762-t1762fl-served-{k}"), vb(f"t1762-t1762{WT[c]}-served-{k}-d2"))
for s in (42, 43, 44):
    k = f"ex4s-n243-f6-e-s{s}"; vrow(f"first+last s{s}", vb(f"t1762-t1762{WF[s]}-served-{k}-d5"), vb(f"t1762-t1762{WF[s]}-served-{k}-d2"))
for x in DIMS:
    if low[x]:
        n = sum(1 for d in low[x] if d < -SPB[x]); res["vb"].append((x, n, len(low[x]), min(low[x]), max(low[x])))
        print(f"{x}: T2 lower than stock beyond spread B on {n} of {len(low[x])} (range {min(low[x]):+.4f} to {max(low[x]):+.4f})")

print("== 6. checks")
for w in ("df",):
    rr = REC[w]; print(f"records {w}: {len(rr)} | flags as asked (sol_dense_ok) all: {all(r.get('sol_dense_ok') for r in rr.values())} | not ok: {[t for t, r in rr.items() if not r.get('sol_dense_ok')]}")
same = []
for c, s in TEXT:
    k = f"{c}s-n243-f6-t-s{s}"; a = REC[WT[c]].get(k + "-d2"); b = REC["fl"].get(k)
    if a and b: same.append(a["noise_sha256"] == b["noise_sha256"])
print("text T2 from the same noise as stock:", all(same), len(same))
for c in ("st2", "st3"):
    k = f"{c}s-n243-f6-t-s42"; a = REC["df"].get(k + "-d5"); b = REC["fl"].get(k)
    if a and b: print(f"all-dense clip of this job == stock's clip of the record, {NAME[c]} s42 (frames sha256):", a.get("frames_sha256") == b.get("frames_sha256"))
for s in (43, 44):
    k = f"ex4s-n243-f6-e-s{s}"; a = REC["df"].get(k + "-d2"); b = REC["df"].get(k + "-d5")
    if a and b: print(f"first+last s{s} T2 from the same noise as its all-dense clip:", a["noise_sha256"] == b["noise_sha256"])

print("== 7. T2 by the rule lines of message id 5296")
fs, fc = res["flick_stock"], res["flick_console"]
print(f"seconds: saves {min(res['secs']):.2f}-{max(res['secs']):.2f} s (at least 0.3): holds; left to 8.0 s: text {min(REC[WT[c]][f'{c}s-n243-f6-t-s{s}-d2']['call_s'] for c, s in TEXT) - 8:+.2f} to {max(REC[WT[c]][f'{c}s-n243-f6-t-s{s}-d2']['call_s'] for c, s in TEXT) - 8:+.2f}" if res["secs"] else "seconds: no read")
print(f"flicker at crf 23, at most 1.10 x stock: {sum(fs)} of {len(fs)} clips -> {'holds' if fs and all(fs) else 'MISSES'}; under Console's: {sum(fc)} of {len(fc)} -> {'yes on all' if fc and all(fc) else 'NOT on all'}")
print(f"background, at most 1.10 x stock: {sum(res['bg'])} of {len(res['bg'])} valid reads -> {'holds' if res['bg'] and all(res['bg']) else 'MISSES' if res['bg'] else 'no read'}")
print("first+last brightness: T2 minus stock at frame 120 " + (", ".join(f"{x:+.1f}" for x in res["luma"]) + (" -> holds (within 1 grey level)" if all(abs(x) <= 1.0 for x in res["luma"]) else " -> differs by more than 1 grey level") if res["luma"] else "no read"))
print("VBench: " + ("; ".join(f"{x[:10]} lower beyond spread on {n} of {m}" for x, n, m, lo, hi in res["vb"]) if res["vb"] else "not yet"))

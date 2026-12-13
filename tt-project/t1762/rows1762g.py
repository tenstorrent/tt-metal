"""rows1762g.py: the lines of arm T3 (forwards 2-3 sparse, 1 and 4-6 dense, tau 1.25) of task 1762 (message id 5386),
beside T2 (2-4 sparse) and stock, on the nine clips of job t1762dg1-185436 (label t1762dg-served: -d3 = T3, -d2 = T2,
-d5 = all dense = stock, one job, one box, same noise), and the lines of rule block 6 for both arms. From the job's
records, the reads of post1762g.sh (T3), post1762t.sh / post1762f.sh (T2) and the VBench logs (CPU and device)."""
import json, os, re, hashlib
D = "/home/smarton/fasth3/data/flash-still/out"; S = "/home/smarton/fasth3/private/flash-still/rows"
V = "/home/smarton/fasth3/data/flash-still/vb/logs"; VD = "/home/smarton/fasth3/data/flash-still/vb/logs-dev"
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness"]
SPB = {"subject_consistency": 0.00049, "background_consistency": 0.00084, "imaging_quality": 0.00021, "motion_smoothness": 0.00030}
CONSOLE = {42: (0.15, 0.14), 43: (0.15, 0.17), 44: (0.18, 0.15)}   # Console LightX2V first+last at crf 23: sign text, leaves (rows/fl-console.txt)
def load(lab):
    out = {}; p = f"{D}/{lab}/results.jsonl"
    if not os.path.exists(p): return out
    for l in open(p):
        r = json.loads(l); out[os.path.basename(r["clip"]).replace(".mp4", "").replace(lab + "-", "")] = r
    return out
G = load("t1762dg-served"); FL = load("t1762fl-served")
def fj(p, side, key="on_own_mask"):
    try: return json.load(open(p))[side][key]
    except Exception: return None
def first(w, tok, enc="crf23"):
    try: t = open(f"{S}/{w}/first-{tok}-{enc}.txt").read()
    except Exception: return None
    m = re.search(r"static text ([0-9.]+) leaves ([0-9.]+)", t); d = re.search(r"dark ([0-9.]+) \|(.*?)\| soft", t)
    return (float(m.group(1)), float(m.group(2)), d.group(1) + d.group(2).rstrip()) if m else None
def vbf(p):
    if not os.path.exists(p): return None
    for ln in open(p, errors="replace"):
        if ln.startswith("VB "): return json.loads(ln[3:])
    return None
bg = {}
for w in ("dt", "df", "dg"):
    if os.path.exists(f"{S}/{w}/bg.jsonl"):
        for l in open(f"{S}/{w}/bg.jsonl"):
            r = json.loads(l); bg[r["label"]] = r
TEXT = [(c, s) for c in ("st1", "st2", "st3") for s in (42, 43)]; FLS = (42, 43, 44)
WT = {"st1": "dt", "st2": "df", "st3": "df"}; WF = {42: "dt", 43: "df", 44: "df"}
NAME = {"st1": "cafe", "st2": "library", "st3": "doorstep"}
tk = lambda c, s: f"{c}s-n243-f6-t-s{s}"; ek = lambda s: f"ex4s-n243-f6-e-s{s}"
CLIPS = [(f"text {NAME[c]} s{s}", tk(c, s), "text") for c, s in TEXT] + [(f"first+last s{s}", ek(s), "first+last") for s in FLS]
res = {"t3_flick": [], "t2_console": [], "t3_console": [], "bg3": [], "bg2": [], "luma3": []}

print("== 1. seconds, one job (t1762dg1-185436) on yyz2-c21u08, same noise; target 8.0 s; text padded 73728, first+last padded 77824")
print("clip | padded | stock s (load1) | T2 s (load1) | T3 s (load1) | T2 saves | T3 saves | T3 left to 8.0 s | forwards T3 | flags T3")
sv = {"T2": {"text": [], "first+last": []}, "T3": {"text": [], "first+last": []}}; cs_ = {"T2": {"text": [], "first+last": []}, "T3": {"text": [], "first+last": []}, "stock": {"text": [], "first+last": []}}
for name, k, kind in CLIPS:
    st, t2, t3 = G.get(k + "-d5"), G.get(k + "-d2"), G.get(k + "-d3")
    if not (st and t2 and t3): print(f"{name} | (no record)"); continue
    fs = t3["forward_start_t"]; stp = t3["step_t"]; fw = [stp[0] - fs[0]] + [stp[i] - stp[i - 1] for i in range(1, len(stp))]
    flags = "".join("D" if x else "s" for x in t3.get("sol_dense_set", [])[-len(fw):])
    sv["T2"][kind].append(st["call_s"] - t2["call_s"]); sv["T3"][kind].append(st["call_s"] - t3["call_s"])
    for a, r in (("stock", st), ("T2", t2), ("T3", t3)): cs_[a][kind].append(r["call_s"])
    print(f"{name} | {t3['padded']} | {st['call_s']:.2f} ({st['host']['load1']:.1f}) | {t2['call_s']:.2f} ({t2['host']['load1']:.1f}) | {t3['call_s']:.2f} ({t3['host']['load1']:.1f}) | {st['call_s'] - t2['call_s']:.2f} | {st['call_s'] - t3['call_s']:.2f} | {t3['call_s'] - 8:+.2f} | " + " ".join(f"{x:.2f}" for x in fw) + f" | {flags} ok={t3.get('sol_dense_ok')}")
for a in ("stock", "T2", "T3"):
    print(f"{a}: text {min(cs_[a]['text']):.2f}-{max(cs_[a]['text']):.2f} s, first+last {min(cs_[a]['first+last']):.2f}-{max(cs_[a]['first+last']):.2f} s" + ("" if a == "stock" else f" | saves text {min(sv[a]['text']):.2f}-{max(sv[a]['text']):.2f} s, first+last {min(sv[a]['first+last']):.2f}-{max(sv[a]['first+last']):.2f} s | left to 8.0 s: text {min(cs_[a]['text']) - 8:+.2f} to {max(cs_[a]['text']) - 8:+.2f}, first+last {min(cs_[a]['first+last']) - 8:+.2f} to {max(cs_[a]['first+last']) - 8:+.2f}"))

print("== 2. text: still-area flicker at crf 23 on the clip's own still area (grey levels a frame); exported in brackets")
print("clip | stock | 1.2 x stock | Console LightX2V (own clip, own still area) | T2 | T3 | T3 x stock | T3 against 1.2 x stock | T3 against Console | T2 x stock | T2 against Console")
for c, s in TEXT:
    k = tk(c, s); p3 = f"{S}/dg/flicker-{k}-d3-crf23.json"; b = fj(p3, "base"); a3 = fj(p3, "arm"); a3e = fj(f"{S}/dg/flicker-{k}-d3-export.json", "arm")
    p2 = f"{S}/{WT[c]}/flicker-{k}-d2-crf23.json"; a2 = fj(p2, "arm"); b2 = fj(p2, "base")
    cp = f"{S}/dt/flicker-console-s{s}-crf23.json" if c == "st1" else f"{S}/df/flicker-console-{c}-s{s}-crf23.json"; cv = fj(cp, "arm")
    if a3 is None or b is None: print(f"{NAME[c]} s{s} | (not read)"); continue
    ok = a3 <= 1.2 * b; res["t3_flick"].append(ok)
    if cv is not None: res["t3_console"].append(a3 <= cv)
    if cv is not None and a2 is not None: res["t2_console"].append(a2 <= cv)
    print(f"{NAME[c]} s{s} | {b:.4f} | {1.2 * b:.4f} | {'-' if cv is None else f'{cv:.4f}'} | {'-' if a2 is None else f'{a2:.4f}'} | {a3:.4f} ({'-' if a3e is None else f'{a3e:.4f}'}) | {a3 / b:.2f} | {'holds' if ok else 'OVER'} | {'-' if cv is None else 'under' if a3 <= cv else 'OVER'} | {'-' if a2 is None or not b2 else f'{a2 / b2:.2f}'} | {'-' if cv is None or a2 is None else 'under' if a2 <= cv else 'OVER'}")

print("== 3. first+last: flicker in the two fixed windows at crf 23 (sign text | leaves) and brightness against the start picture")
print("luma lines are read on raw clips; the serving host applies its own start-picture correction for users (Flash: not stated)")
print("first.py prints two decimals: the finer figures of section 3b decide a ratio near its bar")
print("seed | stock text | leaves | T2 text | leaves | T3 text | leaves | Console text | leaves | T3 x stock text | leaves | T3 against 1.2 x stock | T3 against Console | T2 against Console | luma f0 and change at 1,2,4,8,12,24,48,120: stock ; T3")
FLROW = {}
for s in FLS:
    k = ek(s); st = first("dg", k + "-d5"); a3 = first("dg", k + "-d3"); a2 = first(WF[s], k + "-d2"); cs = CONSOLE[s]
    if not st or not a3: print(f"s{s} | (not read)"); continue
    hs = [a3[i] <= 1.2 * st[i] for i in (0, 1)]; un3 = [a3[i] <= cs[i] for i in (0, 1)]; un2 = [a2[i] <= cs[i] for i in (0, 1)] if a2 else None
    FLROW[s] = (all(hs), all(un3), None if un2 is None else all(un2))
    lum = lambda x: (lambda m: float(m.group(1)) if m else None)(re.search(r"120:(-?[0-9.]+)", x))
    l0, l1 = lum(st[2]), lum(a3[2])
    if l0 is not None and l1 is not None: res["luma3"].append(l1 - l0)
    print(f"s{s} | {st[0]} | {st[1]} | {'-' if not a2 else a2[0]} | {'-' if not a2 else a2[1]} | {a3[0]} | {a3[1]} | {cs[0]} | {cs[1]} | {a3[0] / st[0]:.2f} | {a3[1] / st[1]:.2f} | text {'holds' if hs[0] else 'over'}, leaves {'holds' if hs[1] else 'over'} | text {'under' if un3[0] else 'OVER'}, leaves {'under' if un3[1] else 'OVER'} | {'-' if un2 is None else 'under' if all(un2) else 'OVER'} | {st[2]} ; {a3[2]}")
if res["luma3"]: print("T3 minus stock, luma change at frame 120 (grey levels): " + ", ".join(f"{x:+.1f}" for x in res["luma3"]))
fine = f"{S}/dg/fine.json"
FINE = json.load(open(fine)) if os.path.exists(fine) else {}
if FINE:
    print("== 3b. first+last, the same two windows with four decimals (fine1762g.py: first.py's own functions, crf 23)")
    for s in FLS:
        st, a2, a3 = FINE.get(f"{ek(s)}-d5"), FINE.get(f"{ek(s)}-d2"), FINE.get(f"{ek(s)}-d3")
        if not st or not a3: continue
        hs = [a3[i] <= 1.2 * st[i] for i in (0, 1)]; FLROW[s] = (all(hs), FLROW.get(s, (0, True, None))[1], FLROW.get(s, (0, 0, None))[2])
        print(f"s{s} | stock {st[0]:.4f} {st[1]:.4f} | T2 " + (f"{a2[0]:.4f} {a2[1]:.4f} (x stock {a2[0] / st[0]:.2f} {a2[1] / st[1]:.2f})" if a2 else "-") + f" | T3 {a3[0]:.4f} {a3[1]:.4f} | T3 x stock {a3[0] / st[0]:.2f} {a3[1] / st[1]:.2f} | against 1.2 x stock: text {'holds' if hs[0] else 'over'}, leaves {'holds' if hs[1] else 'over'}")
for s in FLS:
    if s in FLROW:
        res["t3_flick"].append(FLROW[s][0]); res["t3_console"].append(FLROW[s][1])
        if FLROW[s][2] is not None: res["t2_console"].append(FLROW[s][2])

print("== 4. background stability (t990/bgstab.py): swim of the arm on its own still area over stock's (at most 1.10 where the still area is at least 10%)")
def bgrow(name, tok, key):
    r = bg.get(tok)
    if not r: print(f"{name} | (not read)"); return
    sd, sa = r["dense"], r.get("arm_own") or r.get("arm") or {}
    ro = r.get("ratio_own"); ok = None if ro is None or not r.get("valid") else ro <= 1.10
    if ok is not None: res[key].append(ok)
    print(f"{name} | still share stock {sd.get('static_frac', sd.get('mask_frac'))}, arm {sa.get('static_frac', sa.get('mask_frac'))} | swim stock {sd.get('swim_mean')} | ratio_own {ro} | on stock's mask {r.get('ratio_mean')} | valid {r.get('valid')} | {'-' if ok is None else 'holds' if ok else 'MISSES'}")
for name, k, kind in CLIPS: bgrow(f"T3 {name}", k + "-d3", "bg3")
for name, k, kind in CLIPS: bgrow(f"T2 {name}", k + "-d2", "bg2")

print("== 5. VBench against stock's own seed range (rule block 6): per dimension and kind, each clip of the arm at or above stock's lowest score")
print("device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every figure on a page against Console")
print("spread B (CPU, a stock export against its crf 23 re-encode): subject 0.00049, background 0.00084, imaging 0.00021, motion 0.00030")
def cpu(k, d, kind):
    if d == "d5" and kind == "text": return vbf(f"{V}/t1762-t1762fl-served-{k}.log")
    for w in ("dt", "df"):
        r = vbf(f"{V}/t1762-t1762{w}-served-{k}-{d}.log")
        if r: return r
    return vbf(f"{V}/t1762-t1762dg-served-{k}-{d}.log")
dev = lambda k, d, kind: vbf(f"{VD}/t1762g-{k}-{d}.log")
VERD = {}
for bname, get in (("device", dev), ("CPU", cpu)):
    for arm, d in (("T2", "d2"), ("T3", "d3")):
        for kind in ("text", "first+last"):
            ks = [(n, k) for n, k, kd in CLIPS if kd == kind]
            st = [get(k, "d5", kind) for n, k in ks]; ar = [get(k, d, kind) for n, k in ks]
            if not all(st) or not all(ar):
                print(f"{bname} | {arm} | {kind} | (not yet: stock {sum(1 for x in st if x)} of {len(ks)}, arm {sum(1 for x in ar if x)} of {len(ks)})"); continue
            for x in DIMS:
                lo, hi = min(r[x] for r in st), max(r[x] for r in st); av = [r[x] for r in ar]
                n0 = sum(1 for v in av if v >= lo); n1 = sum(1 for v in av if v >= lo - SPB[x]); mg = min(av) - lo
                pp = [a[x] - b[x] for a, b in zip(ar, st)]
                word = "inside" if n0 == len(av) else "outside (inside with the scorer's spread)" if n1 == len(av) else "outside"
                VERD.setdefault((bname, arm), []).append((kind, x, word, mg))
                print(f"{bname} | {arm} | {kind} | {x} | stock {lo:.4f} to {hi:.4f} | arm {min(av):.4f} to {max(av):.4f} | at or above stock's lowest: {n0} of {len(av)} (with spread {n1}) | lowest arm clip minus stock's lowest {mg:+.4f}{' WITHIN 0.002 OF THE BAR' if abs(mg) <= 0.002 else ''} | {word} | arm minus stock of the same noise: {min(pp):+.4f} to {max(pp):+.4f}")
for (bname, arm), rows in VERD.items():
    out = [f"{kind} {x[:10]} ({mg:+.4f})" for kind, x, w, mg in rows if w != "inside"]
    near = [f"{kind} {x[:10]} ({mg:+.4f})" for kind, x, w, mg in rows if abs(mg) <= 0.002]
    print(f"{bname} {arm}: {len(rows)} lines, inside on {sum(1 for r in rows if r[2] == 'inside')}; not inside: {out or 'none'}; within 0.002 of the bar: {near or 'none'}")
print("per clip (device | CPU), stock, T2, T3:")
for n, k, kind in CLIPS:
    for bname, get in (("device", dev), ("CPU", cpu)):
        rr = [get(k, d, kind) for d in ("d5", "d2", "d3")]
        if not any(rr): continue
        print(f"{n} | {bname} | " + " | ".join(f"{x[:10]} " + " ".join("-" if r is None else f"{r[x]:.4f}" for r in rr) for x in DIMS))

print("== 6. checks")
print(f"records of the job: {len(G)} | flags as asked (sol_dense_ok) all: {all(r.get('sol_dense_ok') for r in G.values())}")
print("each arm clip from the same noise as its all-dense clip:", all(G[k + d]["noise_sha256"] == G[k + "-d5"]["noise_sha256"] for n, k, kd in CLIPS for d in ("-d2", "-d3")))
print("this job's all-dense text clips == the record's stock clips (frames sha256):", [G[tk(c, s) + "-d5"].get("frames_sha256") == FL.get(tk(c, s), {}).get("frames_sha256") for c, s in TEXT])
def md5(p):
    try: return hashlib.md5(open(p, "rb").read()).hexdigest()
    except Exception: return None
tw = []
for c, s in TEXT: tw.append(md5(f"{D}/t1762dg-served/t1762dg-served-{tk(c, s)}-d2.mp4") == md5(f"{D}/t1762{WT[c]}-served/t1762{WT[c]}-served-{tk(c, s)}-d2.mp4"))
for s in FLS: tw.append(md5(f"{D}/t1762dg-served/t1762dg-served-{ek(s)}-d2.mp4") == md5(f"{D}/t1762{WF[s]}-served/t1762{WF[s]}-served-{ek(s)}-d2.mp4"))
print("this job's T2 clips == the earlier jobs' T2 clips (file md5):", tw)

print("== 7. rule block 6")
f3, c2, c3 = res["t3_flick"], res["t2_console"], res["t3_console"]
print(f"T2 flicker line (at or under Console's on every clip): {sum(c2)} of {len(c2)} -> {'holds' if c2 and all(c2) else 'MISSES'}")
print(f"T3 flicker line (at or under 1.2 x stock on every clip): {sum(f3)} of {len(f3)} -> {'holds' if f3 and all(f3) else 'MISSES'}; under Console's on {sum(c3)} of {len(c3)}")
print(f"background (at most 1.10 x stock, valid reads): T3 {sum(res['bg3'])} of {len(res['bg3'])}; T2 {sum(res['bg2'])} of {len(res['bg2'])}")
print("first+last brightness: T3 minus stock at frame 120 " + (", ".join(f"{x:+.1f}" for x in res["luma3"]) if res["luma3"] else "no read"))

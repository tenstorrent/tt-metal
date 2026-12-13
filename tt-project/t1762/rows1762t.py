"""rows1762t.py: rows of the dense-tail clips of task 1762 (message id 5339), from the records and the reads of post1762t.sh.
Prints seconds with the split, still-area flicker (text: clip's own still area; first+last: sign text and leaves) as exported
and at crf 23 beside stock, the 2-6 arm and Console, the background row, the checks, and the verdict by RULE.txt block 4."""
import json, os, re, sys
D = "/home/smarton/fasth3/data/flash-still/out"; S = "/home/smarton/fasth3/private/flash-still/rows"; W = S + "/dt"
LAB = "t1762dt-served"; CONSOLE = {"text": 0.15, "leaves": 0.14}   # Console LightX2V first+last seed 42 at crf 23 (rows/fl-console.txt)
def load(lab):
    out = {}
    p = f"{D}/{lab}/results.jsonl"
    if not os.path.exists(p): return out
    for l in open(p):
        r = json.loads(l); out[os.path.basename(r["clip"]).replace(".mp4", "").replace(lab + "-", "")] = r
    return out
dt, fl, fa = load(LAB), load("t1762fl-served"), load("t1762fa-served")
def split(r):
    m = r["marks"]; st = r["step_t"]; fs = r["forward_start_t"]
    enc = m["encoder:end"] - m["encoder:start"]; setup = fs[0] - m["encoder:end"]
    fw = [st[0] - fs[0]] + [st[i] - st[i - 1] for i in range(1, len(st))]
    tail = m["denoising:end"] - st[-1]; aud = m["audio:end"] - m["audio:start"]; vae = m["vae:end"] - m["vae:start"]
    rest = r["call_s"] - (enc + setup + sum(fw) + tail + aud + vae)
    return enc, setup, fw, tail, aud, vae, rest
def secs(name, r):
    enc, setup, fw, tail, aud, vae, rest = split(r)
    flags = "".join("D" if x else "s" for x in r.get("sol_dense_set", [])[-len(fw):]) or "-"
    return (f"{name} | padded {r['padded']} | {r['call_s']:.2f} s (gap to 8.0: {r['call_s'] - 8:+.2f}) | enc {enc:.2f} set-up {setup:.2f} | fwd "
            + " ".join(f"{x:.2f}" for x in fw) + f" = {sum(fw):.2f} | after {tail:.2f} audio {aud:.2f} video dec {vae:.2f} rest {rest:.2f} | flags {flags} ok={r.get('sol_dense_ok')} | load1 {r['host']['load1']:.1f}")
def fj(p, side):
    try: return json.load(open(p))[side]["on_own_mask"]
    except Exception: return None
def first(tok, enc):
    try: t = open(f"{W}/first-{tok}-{enc}.txt").read()
    except Exception: return None
    m = re.search(r"static text ([0-9.]+) leaves ([0-9.]+)", t); d = re.search(r"dark ([0-9.]+) \|(.*?)\| soft", t)
    return (float(m.group(1)), float(m.group(2)), d.group(1) + d.group(2).rstrip()) if m else None
bg = {}
if os.path.exists(W + "/bg.jsonl"):
    for l in open(W + "/bg.jsonl"):
        r = json.loads(l); bg[r["label"]] = r
def bgs(tok):
    r = bg.get(tok)
    if not r: return "bg -"
    return f"bg ratio_own {r.get('ratio_own')} (mean {r.get('ratio_mean')}, valid {r.get('valid')}, still {r['dense'].get('mask_frac')})"
NAMES = {0: "2-6 sparse", 1: "T1 sparse 2-5", 2: "T2 sparse 2-4", 3: "sparse 2-3", 4: "sparse 2 only", 5: "all dense"}
holds = {1: [], 2: [], 3: [], 4: [], 5: []}
under = {1: [], 2: [], 3: [], 4: [], 5: []}  # RULE.txt block 5: under Console's figure, each clip or window
print("== text, cafe prompt (st1), padded 73728, yyz2-c21u08: seconds")
for s in (42, 43):
    k = f"st1s-n243-f6-t-s{s}"
    if k in fl: print(secs(f"s{s} stock", fl[k]))
    if k in fa: print(secs(f"s{s} 2-6 sparse", fa[k]))
    for d in (1, 2, 3, 4, 5):
        if f"{k}-d{d}" in dt: print(secs(f"s{s} {NAMES[d]}", dt[f"{k}-d{d}"]))
print("== text: still-area flicker, clip's own still area (grey levels a frame): exported | crf 23 | x stock at crf 23")
for s in (42, 43):
    k = f"st1s-n243-f6-t-s{s}"
    b23 = fj(f"{S}/flicker-text-st1-s{s}-crf23.json", "base"); a23 = fj(f"{S}/flicker-text-st1-s{s}-crf23.json", "arm")
    be = fj(f"{S}/flicker-text-st1-s{s}-export.json", "base"); ae = fj(f"{S}/flicker-text-st1-s{s}-export.json", "arm")
    if b23: print(f"s{s} stock | {be:.4f} | {b23:.4f} | 1.00"); print(f"s{s} 2-6 sparse | {ae:.4f} | {a23:.4f} | {a23 / b23:.1f}")
    c23 = fj(f"{W}/flicker-console-s{s}-crf23.json", "arm"); ce = fj(f"{W}/flicker-console-s{s}-export.json", "arm")
    if c23 is not None:
        cj = json.load(open(f"{W}/flicker-console-s{s}-crf23.json"))["arm"]
        print(f"s{s} Console LightX2V (its own clip and still area, {cj.get('own_mask_pixels')} still pixels) | {ce if ce is None else round(ce, 4)} | {c23:.4f} | {c23 / b23:.2f}")
    for d in (1, 2, 3, 4, 5):
        v23 = fj(f"{W}/flicker-{k}-d{d}-crf23.json", "arm"); ve = fj(f"{W}/flicker-{k}-d{d}-export.json", "arm")
        if v23 is None: continue
        ok = v23 <= 1.10 * b23; holds[d].append(ok)
        if c23 is not None: under[d].append(v23 < c23)
        print(f"s{s} {NAMES[d]} | {ve if ve is None else round(ve, 4)} | {v23:.4f} | {v23 / b23:.2f} | {'holds' if ok else 'misses'} (limit 1.10) | {'-' if c23 is None else 'under Console' if v23 < c23 else 'over Console'} | {bgs(f'{k}-d{d}')}")
w = fj(f"{W}/flicker-wst1s-n243-f6-t-s42-crf23.json", "arm")
if w is not None: print(f"check: this job's own 2-6 clip (warm-up, seed 42) at crf 23: {w:.4f}")
print("== first+last (case ex4 of task 1736's clips, seed 42), padded 77824, yyz2-c21u08: seconds")
k = "ex4s-n243-f6-e-s42"
for d in (5, 0, 1, 2, 3, 4):
    t = k if d == 0 else f"{k}-d{d}"
    if t in dt: print(secs(("stock = all dense, same job" if d == 5 else NAMES[d]), dt[t]))
print("== first+last: flicker in the two fixed windows (grey levels a frame): sign text | leaves, exported then crf 23")
print(f"Console LightX2V crf 23 seed 42: sign text {CONSOLE['text']} | leaves {CONSOLE['leaves']}; task 1736's clips (d35u02, crf 17 -> 23): stock 0.07 | 0.05, 2-6 sparse 0.16 | 0.22")
st5 = first(f"{k}-d5", "crf23")
for d in (5, 0, 1, 2, 3, 4):
    t = k if d == 0 else f"{k}-d{d}"; a = first(t, "crf23"); e = first(t, "export")
    if not a: continue
    line = f"{('stock = all dense' if d == 5 else NAMES[d])} | exported {e[0] if e else '-'} | {e[1] if e else '-'} | crf 23 {a[0]} | {a[1]}"
    if st5 and d != 5:
        oks = [a[i] <= 1.10 * st5[i] or a[i] < CONSOLE[n] for i, n in ((0, "text"), (1, "leaves"))]
        oks = [a[i] <= 1.10 * st5[i] for i in (0, 1)]; un = [a[i] < CONSOLE[n] for i, n in ((0, "text"), (1, "leaves"))]
        if d in holds: holds[d].append(all(oks)); under[d].append(all(un))
        line += f" | x stock {a[0] / st5[0]:.2f} | {a[1] / st5[1]:.2f} | text {'holds' if oks[0] else 'misses'}, leaves {'holds' if oks[1] else 'misses'} (limit 1.10 x stock) | under Console: text {un[0]}, leaves {un[1]} | {bgs(t)}"
    print(line + f" | luma f0 and change at 1,2,4,8,12,24,48,120: {a[2]}")
print("== checks")
n = [x for x in dt.values()]
print("records:", len(dt), "| sol_dense_ok all:", all(r.get("sol_dense_ok") for r in n), "| not ok:", [t for t, r in dt.items() if not r.get("sol_dense_ok")])
for s in (42, 43):
    k1 = f"st1s-n243-f6-t-s{s}"
    same = {t: r["noise_sha256"] == fl[k1]["noise_sha256"] for t, r in dt.items() if t.startswith(k1) or t == "w" + k1} if k1 in fl else {}
    print(f"text s{s} same noise as stock:", all(same.values()), len(same))
if "wst1s-n243-f6-t-s42" in dt and "st1s-n243-f6-t-s42" in fa:
    print("this job's 2-6 warm-up clip frames == the 2-6 clip of the record:", dt["wst1s-n243-f6-t-s42"].get("frames_sha256") == fa["st1s-n243-f6-t-s42"].get("frames_sha256"))
if "st1s-n243-f6-t-s42-d5" in dt and "st1s-n243-f6-t-s42" in fl:
    print("all-dense clip frames == stock's:", dt["st1s-n243-f6-t-s42-d5"].get("frames_sha256") == fl["st1s-n243-f6-t-s42"].get("frames_sha256"))
N1736 = {"video": "86f4a49fd5b0211e64e8a6424a547a9babceef4760b04b80db643536c0fd905c", "audio": "0373310fab9b8f55dd36ae255201ae83b4621eca15c6a0e0b4544a16d3feb345"}
fle = {t: r["noise_sha256"] for t, r in dt.items() if "ex4s" in t}
print("first+last same noise as task 1736's seed-42 clips:", all(json.dumps(v, sort_keys=True) == json.dumps(N1736, sort_keys=True) or v == N1736 for v in fle.values()), len(fle), "|", str(next(iter(fle.values()), ""))[:120])
print("== verdict (RULE.txt block 4: each of the three clips at most 1.10 x stock at crf 23, or under Console's on both kinds)")
for d in (1, 2, 3, 4, 5):
    v = "no read" if not holds[d] else "holds at stock's level" if all(holds[d]) else "under Console's, over stock's" if under[d] and len(under[d]) == len(holds[d]) and all(under[d]) else "misses"
    print(f"{NAMES[d]}: at most 1.10 x stock {holds[d]} | under Console's {under[d]} -> {v}")

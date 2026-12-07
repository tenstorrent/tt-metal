"""tpsum1422.py: task #1422, the rows of RULE-addendum-twopass.txt (T1-T5) from the files tp1422.sh's post step wrote
in /home/smarton/fasth3/private/fast-vs-full/tp: bs (SDPA matmul at HiFi2) against as served (S) on the served
two-pass shape (8 LCM small + learned upscaler + 3 LCM full). Prints the table; judges nothing by itself beyond
the pass lines' arithmetic. Hedgehog S = task #1431's clips (blx04 job 537), used only if noise and request agree.
    python -I tpsum1422.py > tp/ROWS.txt
"""
import json
import os
import re

import numpy as np

R = "/home/smarton/fasth3/private/fast-vs-full"
TP = R + "/tp"
O = "/home/smarton/fasth3/data/t1422/out"
S31 = "/home/smarton/fasth3/data/t1431/out/v1t"
HP, MP, SEEDS = "ex4s-10-f8-2p", "mot-10-f8-2p", (44, 42, 43)


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def lines(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip()]
    except (OSError, ValueError):
        return []


def recpath(label, tok, s):
    return (S31 if label == "v1t" else f"{O}/{label}") + f"/{label}-{tok}-s{s}.json"


def short(n):
    out = []
    for e in n if isinstance(n, list) else [n]:
        out.append("/".join(str(e.get(k, ""))[:12] for k in ("video", "audio")) if isinstance(e, dict) else str(e)[:12])
    return " ".join(out)


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(x, nd=2, sign=False):
    return "  n/a" if x is None else (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def pct(a, b):
    return None if a is None or b is None or not b else 100.0 * (a - b) / abs(b)


meth = {m["clip"].replace("-raw.mp4", ""): m for f in ("method.json", "method-mot.json") for m in (load(f"{TP}/{f}") or [])}
crisp = {r["label"]: r for r in lines(TP + "/crisp.jsonl")}
hd = {r["name"]: r for r in lines(TP + "/hd.jsonl")}


def pf(n):
    try:
        t = open(f"{TP}/pf/{n}.txt").read().splitlines()
    except OSError:
        return {}
    d = {}
    m = re.search(r"flicker ([\d.]+)", t[0])
    d["flicker"] = float(m.group(1)) if m else None
    row = {x.split(":")[0].strip(): x.split(":")[1].split() for x in t[1:4] if ":" in x}
    for k in ("detail", "luma"):
        for fr, v in zip(row.get("frame", []), row.get(k, [])):
            d[f"{k}{fr}"] = float(v)
    return d


def dips(w):
    d = {}
    try:
        for x in open(f"{TP}/dip-{w}.txt"):
            m = re.match(r"(\S+)\s+frames (\d+) mean c ([\d.]+)\s+deepest dip (-?[\d.]+) % at frames (\d+)-(\d+)", x)
            if m:
                d[m.group(1)] = (float(m.group(4)), int(m.group(5)), x.split("dips over")[-1].strip())
    except OSError:
        pass
    return d


def bandc(n, win):
    r = crisp.get(n)
    if not r or win not in r["win"]:
        return None
    return float(np.nanmean(np.array(r["win"][win]["c"], dtype=float)[1:]))


DIP = {w: dips(w) for w in ("eyes", "head")}
print("ROWS fast-vs-full erosmax sdpa two-pass: files of tp1422.sh, raw export (x264 veryfast crf 17 mbtree=0, no sharpen)")
print("\n== same request? (noise sha256 video/audio of both passes, request keys, prompt)")
ok = {}
for tok, base in ((HP, "v1t"), (MP, "srv")):
    for s in SEEDS:
        a, b = load(recpath(base, tok, s)), load(recpath("bs", tok, s))
        if not a or not b:
            print(f"{tok}-s{s}: record missing ({base} {'yes' if a else 'no'}, bs {'yes' if b else 'no'})")
            continue
        same = (a.get("noise_sha256") == b.get("noise_sha256"), a.get("request_env") == b.get("request_env"),
                a.get("prompt_sha256") == b.get("prompt_sha256"))
        ok[(tok, s)] = all(same)
        print(f"{tok}-s{s}: noise {'same' if same[0] else 'DIFFERENT'} ({short(a.get('noise_sha256'))} | {short(b.get('noise_sha256'))})"
              f" request keys {'same' if same[1] else 'DIFFERENT'} prompt {'same' if same[2] else 'DIFFERENT'}")
        if not same[1]:
            print("   S :", a.get("request_env"), "\n   bs:", b.get("request_env"))

print("\n== hedgehog start picture, 10 s 1344x768, 8+3 LCM two passes")
print("clip                        sign leaves still  fur | fur detail f8 f24 f120 | luma f0 f8 f24 f120 | band c eyes quill | dip eyes head | D own pic")
col = {}
for s in SEEDS:
    for lab in ("v1t", "bs"):
        n = f"{lab}-{HP}-s{s}"
        m, p, h = meth.get(n), pf(n), hd.get(n)
        if not m and not p:
            continue
        v = {"sign": m and m["static_text"], "leaves": m and m["static_leaves"], "still": m and m["static_still"], "fur": p.get("flicker"),
             "d8": p.get("detail8"), "d24": p.get("detail24"), "d120": p.get("detail120"),
             "l0": m and m["luma"]["0"]["mean"], "l8": m and m["luma"]["8"]["mean"], "l24": m and m["luma"]["24"]["mean"],
             "l120": m and m["luma"]["120"]["mean"], "ce": bandc(n, "eyes"), "cq": bandc(n, "quill"),
             "de": DIP["eyes"].get(n, (None,))[0], "dh": DIP["head"].get(n, (None,))[0],
             "D": h and h["own"]["D"], "Dp": h and h["picture"]["D"]}
        col[(lab, s)] = v
        print(f"{n:27s} {fmt(v['sign'])} {fmt(v['leaves'])}  {fmt(v['still'])} {fmt(v['fur'])} |  {fmt(v['d8'])} {fmt(v['d24'])} {fmt(v['d120'])}"
              f"       | {fmt(v['l0'],1,1)} {fmt(v['l8'],1,1)} {fmt(v['l24'],1,1)} {fmt(v['l120'],1,1)} | {fmt(v['ce'],3)} {fmt(v['cq'],3)}"
              f"      | {fmt(v['de'],1,1)} {fmt(v['dh'],1,1)} | {v['D']} {v['Dp']}")
both = [s for s in SEEDS if ("v1t", s) in col and ("bs", s) in col]
if both:
    mS = {k: mean([col[("v1t", s)][k] for s in both]) for k in col[("v1t", both[0])]}
    mB = {k: mean([col[("bs", s)][k] for s in both]) for k in mS}
    print(f"\nmeans over seeds {both} (S, bs, change):")
    for k, name in (("sign", "sign flicker"), ("leaves", "leaves flicker"), ("still", "still flicker"), ("fur", "fur flicker"),
                    ("ce", "band c eyes"), ("cq", "band c quill"), ("d8", "fur detail f8"), ("d24", "fur detail f24"), ("d120", "fur detail f120")):
        print(f"  {name:16s} S {fmt(mS[k],3)}  bs {fmt(mB[k],3)}  {fmt(pct(mB[k], mS[k]),1,1)} %")
    for k, name in (("de", "dip eyes"), ("dh", "dip head"), ("l0", "luma f0"), ("l8", "luma f8"), ("l24", "luma f24"), ("l120", "luma f120")):
        d = None if mS[k] is None or mB[k] is None else mB[k] - mS[k]
        print(f"  {name:16s} S {fmt(mS[k],2,1)}  bs {fmt(mB[k],2,1)}  {fmt(d,2,1)} {'points' if k[0]=='d' else 'grey levels'}")
    p = lambda k: pct(mB[k], mS[k])
    T1 = None if None in (p("sign"), p("leaves"), p("fur")) else (p("sign") <= -3 and p("leaves") <= -3 and p("fur") < 3)
    T2 = None if None in (p("ce"), p("cq"), mB["de"], mB["dh"]) else (p("ce") > -3 and p("cq") > -3 and mB["de"] - mS["de"] >= -3 and mB["dh"] - mS["dh"] >= -3)
    T3 = None if None in [mB[k] for k in ("l0", "l8", "l24", "l120")] else all(abs(mB[k] - mS[k]) <= 1.0 for k in ("l0", "l8", "l24", "l120"))
    dD = [(s, col[("v1t", s)]["D"], col[("bs", s)]["D"]) for s in both if col[("bs", s)]["D"] is not None and col[("v1t", s)]["D"] is not None]
    T4 = None if not dD else all(b <= a + 1 for _, a, b in dD)
    word = lambda t: "no rows" if t is None else ("holds" if t else "MISSED")
    print(f"\nT1 flicker (sign and leaves lower by >= 3 %, fur not higher by >= 3 %): {word(T1)}")
    print(f"T2 thin lines (band c eyes and quill not lower by >= 3 %; dip not deeper by > 3 points): {word(T2)}")
    print(f"T3 luma within 1.0 grey level of S at frames 0 / 8 / 24 / 120: {word(T3)}")
    print(f"T4 head dip D of frames 1-8, lossless, S -> bs a seed: {', '.join(f's{s} {a} -> {b}' for s, a, b in dD)}: {word(T4)}")
    print("seeds whose S is the same request:", [s for s in both if ok.get((HP, s))], "of", both)
for w in ("eyes", "head"):
    for n, (d, fr, more) in DIP[w].items():
        print(f"  dip {w} {n}: {d:+.1f} % at frame {fr}; dips over{more}")

print("\n== motion scene (tracking shot along shopfronts), text job, 8+3 LCM two passes")
bg = {r["label"]: r for r in lines(TP + "/bgstab.jsonl")}
T5 = []
for s in SEEDS:
    k = {}
    for lab in ("srv", "bs"):
        n = f"{lab}-{MP}-s{s}"
        j, m = load(f"{TP}/bgkept/{n}.json"), meth.get(n)
        if j:
            k[lab] = j["kept_min"]
            print(f"{n:27s} kept_min {j['kept_min']:.3f} (25/50/75/100 %: {j['kept_25']} {j['kept_50']} {j['kept_75']} {j['kept_100']})"
                  f" still flicker {fmt(m and m['static_still'])} still share {fmt(m and m.get('still_share'))}")
    b = bg.get(f"bs-vs-S-s{s}")
    if b:
        print(f"  bgstab bs against S s{s}: valid {b.get('valid')} ratio_own {b.get('ratio_own')} ratio_mean {b.get('ratio_mean')}")
    if "srv" in k and "bs" in k and b:
        good = k["bs"] >= k["srv"] - 0.02 and b.get("valid") and b.get("ratio_own") is not None and b["ratio_own"] <= 1.10
        T5.append((s, good))
print("T5 motion (kept_min not under S's by > 0.02, bgstab ratio_own <= 1.10):",
      ", ".join(f"s{s} {'holds' if g else 'MISSED'}" for s, g in T5) or "no rows")

print("\n== device seconds a clip, from the jobs' own records (served two-pass 14.25 s; target 8.0 s)")
warm = {}
for tok, labs in ((HP, ("v1t", "bs")), (MP, ("srv", "bs"))):
    for lab in labs:
        for s in SEEDS:
            r = load(recpath(lab, tok, s))
            if r:
                nb = r.get("arm_renders_before_in_process")
                print(f"{lab}-{tok}-s{s}: render_s {r.get('render_s')} to_denoise_s {r.get('to_denoise_s')} renders before in process {nb} timed {r.get('timed')}")
                if nb and r.get("render_s"):
                    warm.setdefault((lab, tok), []).append(float(r["render_s"]))
for (lab, tok), v in warm.items():
    print(f"warm mean {lab} {tok}: {sum(v)/len(v):.2f} s over {len(v)} clips")

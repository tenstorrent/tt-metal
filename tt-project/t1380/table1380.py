#!/usr/bin/env python3
"""Task #1380: the tables and the reading by RULE-TEXTONLY.txt from post1380.sh's result folder.

  table1380.py <result folder>            the tables as text, then the rule's lines (TABLE.txt)
  table1380.py <result folder> --json     the same figures as one JSON object

Arms: tree = the tree's start-frame request (picture in the prompt and as VAE keyframe), text = text-only prompt
(picture as VAE keyframe alone), full = text-only with every matmul switch at full fidelity, console = TT Console's
LightX2V clips. A missing clip prints as '-' and the lines that need it read CANNOT BE DECIDED. Reads only.
"""
import json
import os
import re
import sys

OUT = "/home/smarton/fasth3/data/t1380/out"
SEEDS = (42, 43, 44)
ARMS = (("tree", "srv-ex4-10-tree"), ("text", "srv-ex4-10-text"), ("full", "full-ex4-10-text"))
LABEL = {"console": "TT Console", "tree": "tree request", "text": "text-only", "full": "text-only, full fidelity"}
FR = (0, 8, 24, 120)
LINE = {8: 2.09, 24: 2.15, 120: 2.01}  # the blur rule's line of 06:25 PST 12-05: TT Console's row less 0.3


def clip(arm, seed, kind="raw"):
    if arm == "console":
        return f"ttc-s{seed}"
    return f"{dict(ARMS)[arm]}-s{seed}-{kind}"


def perframe(R, folder, name):
    p = f"{R}/{folder}/{name}.txt"
    if not os.path.exists(p):
        return None
    t = open(p).read().splitlines()
    m = re.search(r"still (\d+)% flicker ([\d.]+)", t[0])
    fr = [int(v) for v in t[1].split(":")[1].split()]
    de = [float(v) for v in t[2].split(":")[1].split()]
    lu = [float(v) for v in t[3].split(":")[1].split()]
    return {"still": int(m.group(1)), "flicker": float(m.group(2)), "detail": dict(zip(fr, de)), "luma": dict(zip(fr, lu))}


def first(R, name):
    p = f"{R}/first/{name}.txt"
    if not os.path.exists(p):
        return None
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", open(p).read())
    return {"text": float(m.group(1)), "leaves": float(m.group(2))} if m else None


def dark(R, name):
    p = f"{R}/dark/{name}.txt"
    if not os.path.exists(p):
        return None
    t = open(p).read()
    m = re.search(r"601 full: Y0 = ([\d.]+)\*pic ([+-][\d.]+)", t)
    d = {0: (float(m.group(1)), float(m.group(2)))} if m else {}
    for f, a, b in re.findall(r"frame (\d+)\s+vs frame 0 on still pixels: Y = ([\d.]+)\*Y0 ([+-][\d.]+)", t):
        d[int(f)] = (float(a), float(b))
    return d


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if len(v) == len(SEEDS) else None


def f2(x, n=2, w=6):
    return f"{x:{w}.{n}f}" if x is not None else " " * (w - 1) + "-"


def gather(R):
    G = {"pf": {}, "chest": {}, "first": {}, "dark": {}, "bg": {}, "rec": {}}
    for arm in ("console", "tree", "text", "full"):
        for s in SEEDS:
            for kind in ("raw",) if arm == "console" else ("raw", "raw-sharp", "as8"):
                G["pf"][arm, s, kind] = perframe(R, "pf-fur", clip(arm, s, kind))
                G["chest"][arm, s, kind] = perframe(R, "pf-chest", clip(arm, s, kind))
            G["first"][arm, s] = first(R, clip(arm, s))
            G["dark"][arm, s] = dark(R, clip(arm, s))
            G["bg"][arm, s] = jload(f"{R}/bgkept/{clip(arm, s)}.json")
            if arm != "console":
                n = f"{dict(ARMS)[arm]}-s{s}"
                G["rec"][arm, s] = jload(f"{OUT}/{n.split('-')[0]}/{n}.json")
    G["head"] = jload(f"{R}/headdrop.json") or {}
    G["motion"] = jload(f"{R}/motion.json") or {}
    G["rows4"] = {}
    if os.path.exists(f"{R}/rows.jsonl"):
        for ln in open(f"{R}/rows.jsonl"):
            if ln.strip():
                r = json.loads(ln)
                G["rows4"][r["name"]] = r
    G["pairs"] = {}
    if os.path.exists(f"{R}/pairs.jsonl"):
        for ln in open(f"{R}/pairs.jsonl"):
            if ln.strip():
                r = json.loads(ln)
                G["pairs"][r["label"]] = r
    return G


def hname(arm, s):
    return f"ttc-s{s}" if arm == "console" else f"{dict(ARMS)[arm]}-s{s}"


def det(G, key, arm, s, kind, f):
    r = G[key].get((arm, s, kind))
    return r["detail"].get(f) if r else None


def mdet(G, key, arm, kind, f):
    return mean([det(G, key, arm, s, kind, f) for s in SEEDS])


def detail_table(G, key, title, box, P):
    P(f"{title}: BOX={box} MARGIN=16, detail = variance of the Laplacian of Y as a share of the start picture's same window")
    P("  (raw export | sharpened export beside | as served under), frames 0, 8, 24, 120")
    P(f"  {'arm':26s} {'seed':5s} " + " ".join(f"{'f' + str(f):>18s}" for f in FR))
    for arm in ("console", "tree", "text", "full"):
        for s in SEEDS + ("mean",):
            cells = []
            for f in FR:
                if s == "mean":
                    v = [mdet(G, key, arm, k, f) for k in ("raw", "raw-sharp", "as8")]
                else:
                    v = [det(G, key, arm, s, k, f) for k in ("raw", "raw-sharp", "as8")]
                cells.append(f"{f2(v[0], 2, 5)}" + ("" if arm == "console" else f"|{f2(v[1], 2, 5)}|{f2(v[2], 2, 5)}"))
            P(f"  {LABEL[arm]:26s} {str(s):5s} " + " ".join(f"{c:>18s}" for c in cells))
    P("")


VBD = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness", "dynamic_degree")


def vbline(path):
    """the dimensions of the last `VB {json}` line of a fasth3-score log, wherever the json holds them"""
    out = {}
    if not os.path.exists(path):
        return out
    for ln in open(path, errors="replace"):
        if ln.startswith("VB "):
            try:
                d = json.loads(ln[3:])
            except ValueError:
                continue

            def walk(x):
                if isinstance(x, dict):
                    for k, v in x.items():
                        if k in VBD and isinstance(v, (int, float)):
                            out[k] = float(v)
                        else:
                            walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)

            walk(d)
    return out


def reading_head(h):
    if not h or "cannot" in h:
        return "-"
    if h.get("undecided"):
        return "UNDECIDED"
    if h["ducks"]:
        return "DUCKS"
    return "after 8" if h["after8"] else "no"


def build(R):
    G = gather(R)
    L = []
    P = L.append
    J = {}
    P("Task 1380: ErosMax (v1t), hedgehog ex4 start picture, 10 s (243 frames), 1344x768, two passes 8 + 3 as served (LCM)")
    P("arms from the same start noise: tree request (picture in the prompt and as VAE keyframe), text-only prompt (picture")
    P("as VAE keyframe alone), text-only with every matmul switch at full fidelity; TT Console's LightX2V clips beside.")
    P("export: x264 veryfast crf 17 mbtree=0 from the lossless frames (raw); sharpened = -vf unsharp=5:5:0.5:5:5:0;")
    P("as served = serving's tone lift, pin and 8-frame fade. TT Console's clips are measured as delivered.")
    P("")
    detail_table(G, "pf", "Head window", "100,330,320,240", P)
    detail_table(G, "chest", "Chest fur", "270,520,120,90", P)

    P("Flicker (raw export): fur = head window (perframe.py), sign text and leaves = first.py; still pixels % of the head window")
    P(f"  {'arm':26s} {'seed':5s} {'fur':>6s} {'sign':>6s} {'leaves':>6s} {'still%':>6s} {'chest':>6s}")
    fl = {}
    for arm in ("console", "tree", "text", "full"):
        rows = []
        for s in SEEDS:
            pf, fi, ch = G["pf"].get((arm, s, "raw")), G["first"].get((arm, s)), G["chest"].get((arm, s, "raw"))
            rows.append((pf["flicker"] if pf else None, fi["text"] if fi else None, fi["leaves"] if fi else None,
                         pf["still"] if pf else None, ch["flicker"] if ch else None))  # fmt: skip
            P(f"  {LABEL[arm]:26s} {s:<5d} " + " ".join(f2(v) for v in rows[-1][:3]) + f" {f2(rows[-1][3], 0)} {f2(rows[-1][4])}")
        m = [mean([r[i] for r in rows]) for i in range(5)]
        fl[arm] = m
        P(f"  {LABEL[arm]:26s} {'mean':5s} " + " ".join(f2(v) for v in m[:3]) + f" {f2(m[3], 0)} {f2(m[4])}")
    P("")

    P("Luma (dark.py, raw export): frame 0 against the start picture (BT.601 full), then frames 8, 24, 120 against frame 0 on still pixels: slope, offset")
    P(f"  {'arm':26s} {'seed':5s} {'f0 vs picture':>16s} {'f8 vs f0':>14s} {'f24 vs f0':>14s} {'f120 vs f0':>14s}")
    dk = {}
    for arm in ("console", "tree", "text", "full"):
        acc = {f: [] for f in FR}
        for s in SEEDS:
            d = G["dark"].get((arm, s)) or {}
            for f in FR:
                acc[f].append(d.get(f))
            P(f"  {LABEL[arm]:26s} {s:<5d} " + " ".join(
                (f"{d[f][0]:.3f} {d[f][1]:+5.1f}" if f in d else "-").rjust(16 if f == 0 else 14) for f in FR))
        m = {}
        for f in FR:
            ok = [v for v in acc[f] if v]
            m[f] = (sum(v[0] for v in ok) / 3, sum(v[1] for v in ok) / 3) if len(ok) == 3 else None
        dk[arm] = m
        P(f"  {LABEL[arm]:26s} {'mean':5s} " + " ".join(
            (f"{m[f][0]:.3f} {m[f][1]:+5.1f}" if m[f] else "-").rjust(16 if f == 0 else 14) for f in FR))
    P("")

    P("Background kept (bgkept.py, raw export): share of the start picture's background still in place; kept_min is the lowest of 25/50/75/100% of the clip")
    P(f"  {'arm':26s} {'seed':5s} {'25%':>6s} {'50%':>6s} {'75%':>6s} {'100%':>6s} {'min':>6s}")
    bg = {}
    for arm in ("console", "tree", "text", "full"):
        rows = []
        for s in SEEDS:
            b = G["bg"].get((arm, s))
            rows.append([b[k] if b else None for k in ("kept_25", "kept_50", "kept_75", "kept_100", "kept_min")])
            P(f"  {LABEL[arm]:26s} {s:<5d} " + " ".join(f2(v, 3) for v in rows[-1]))
        m = [mean([r[i] for r in rows]) for i in range(5)]
        bg[arm] = m[4]
        P(f"  {LABEL[arm]:26s} {'mean':5s} " + " ".join(f2(v, 3) for v in m))
    P("")

    P("Hair scale | edge scale (task 1334's rows, raw export): fur window 256,464,176,176 at full and at half size, share of the start picture's; frames 8, 24, 120")
    P(f"  {'arm':26s} {'seed':5s} {'f8':>12s} {'f24':>12s} {'f120':>12s}")
    for arm in ("console", "tree", "text", "full"):
        acc = {f: [] for f in (8, 24, 120)}
        for s in SEEDS:
            r = G["rows4"].get(clip(arm, s))
            cells = []
            for f in (8, 24, 120):
                v = r["fur"][str(f)] if r else None
                acc[f].append(v)
                cells.append(f"{v['hair']:.2f}|{v['edge']:.2f}" if v else "-")
            P(f"  {LABEL[arm]:26s} {s:<5d} " + " ".join(f"{c:>12s}" for c in cells))
        cells = []
        for f in (8, 24, 120):
            ok = [v for v in acc[f] if v]
            cells.append(f"{sum(v['hair'] for v in ok) / 3:.2f}|{sum(v['edge'] for v in ok) / 3:.2f}" if len(ok) == 3 else "-")
        P(f"  {LABEL[arm]:26s} {'mean':5s} " + " ".join(f"{c:>12s}" for c in cells))
    P("")

    P("Head drop (RULE-TEXTONLY H1, H2): D = largest move down of the head window over frames 1..8 in px (export|lossless), D16 over frames 1..16;")
    P("  late motion (R7): correlation of the grey frame with the clip's own frame 0 at frames 120 and 239")
    P(f"  {'arm':26s} {'seed':5s} {'D':>7s} {'D16':>7s} {'reading':>10s} {'dy at frames 1..8 (export)':>30s} {'c120':>7s} {'c239':>7s}")
    hd, mo, edges = {}, {}, []
    for arm in ("console", "tree", "text", "full"):
        for s in SEEDS:
            h = G["head"].get(hname(arm, s))
            m = (G["motion"].get(hname(arm, s)) or {}).get("corr") or {}
            hd[arm, s] = h if h and "cannot" not in h else None
            mo[arm, s] = m
            if hd[arm, s]:
                e, l = h["export"]["r24"], (h.get("lossless") or {}).get("r24")
                dd = f"{h['D']}{'*' if h.get('edge') else ''}|{h.get('D_lossless', '-')}"
                if h.get("edge"):
                    edges.append(f"{LABEL[arm]} s{s}: D {h.get('D48')}, D16 {h['export']['r48'].get('D16')}")
                d16 = f"{e.get('D16')}|{l.get('D16') if l else '-'}"
                dys = " ".join(str(e["shift"][str(t)][1]) for t in range(1, 9))
            else:
                dd = d16 = dys = "-"
            P(f"  {LABEL[arm]:26s} {s:<5d} {dd:>7s} {d16:>7s} {reading_head(hd[arm, s]):>10s} {dys:>30s} {f2(m.get('120'), 3, 7)} {f2(m.get('239'), 3, 7)}")
        mm = [mean([mo[arm, s].get(k) for s in SEEDS]) for k in ("120", "239")]
        mo[arm, "mean"] = mm
        P(f"  {LABEL[arm]:26s} {'mean':5s} {'':>7s} {'':>7s} {'':>10s} {'':>30s} {f2(mm[0], 3, 7)} {f2(mm[1], 3, 7)}")
    if edges:
        P("  * a dy of frames 1..8 sits at the 24 px search edge (the window lost the head: a cut or a large move, not a")
        P("    measured drop); the same search at 48 px reads " + "; ".join(edges))
    P("")

    P("Same-noise pairs (raw export, whole frame, mean over the 243 frames): PSNR dB, PCC")
    for lab, what in (("text-vs-tree", "text-only against tree request"), ("full-vs-text", "full fidelity against served switches (both text-only)")):
        for s in SEEDS:
            r = G["pairs"].get(f"{lab}-s{s}")
            P(f"  {what:56s} s{s}  " + (f"PSNR {r['psnr']:.2f}  PCC {r['pcc']:.4f}" if r else "-"))
    P("")

    P("VBench (raw export; TT Console's clips as delivered): subject consistency, background consistency, imaging quality,")
    P("  motion smoothness (tree request and text-only only), dynamic degree (0 or 1 per clip: is the clip 'dynamic' by")
    P("  VBench's flow threshold; rule M1(a) reads its three-seed mean); '-' = not scored")
    P(f"  {'arm':26s} {'seed':5s} {'subject':>8s} {'backgr':>8s} {'imaging':>8s} {'motion':>8s} {'dynamic':>8s}")
    vb = {}
    for arm in ("console", "tree", "text", "full"):
        for s in SEEDS:
            n = hname(arm, s)
            d = {}
            for kind in ("fast", "ms", "dd"):
                d.update(vbline(f"{R}/vb/{n}.{kind}.log"))
            vb[arm, s] = d
            P(f"  {LABEL[arm]:26s} {s:<5d} " + " ".join(f2(d.get(k), 4, 8) for k in VBD))
        mm = {k: mean([vb[arm, s].get(k) for s in SEEDS]) for k in VBD}
        vb[arm, "mean"] = mm
        P(f"  {LABEL[arm]:26s} {'mean':5s} " + " ".join(f2(mm[k], 4, 8) for k in VBD))
    P("")

    P("Seconds per clip (this task's own jobs; the first clip of a process and each arm's first clip are untimed and left out)")
    P(f"  {'arm':26s} {'seed':5s} {'clip':>7s} {'prompt':>7s} {'vae enc':>7s} {'8 small':>8s} {'3 full':>7s} {'denoise':>8s} {'audio':>6s} {'decode':>7s} {'rest':>6s} {'rows':>5s} timed")
    sec = {}
    for arm in ("tree", "text", "full"):
        tm = []
        for s in SEEDS:
            r = G["rec"].get((arm, s))
            if not r:
                P(f"  {LABEL[arm]:26s} {s:<5d} -")
                continue
            st, se = r["step_s"], r["sections_s"]
            rest = r["render_s"] - sum(se.values())
            rows = sum(p.get("rows") or 0 for p in r["prompt"][:1]) if r.get("prompt") else 0
            P(f"  {LABEL[arm]:26s} {s:<5d} {r['render_s']:7.2f} {se['encoder']:7.2f} {se['vae_encode']:7.2f} {sum(st[:8]):8.2f} {sum(st[8:]):7.2f} "
              f"{se['denoising']:8.2f} {se['audio']:6.2f} {se['vae']:7.2f} {rest:6.2f} {rows:5d} {'yes' if r['timed'] else 'no'}")
            if r["timed"]:
                tm.append(r["render_s"])
        sec[arm] = sum(tm) / len(tm) if tm else None
        P(f"  {LABEL[arm]:26s} {'mean':5s} {f2(sec[arm], 2, 7)}  (timed clips: {len(tm)})")
    P("  whole clip = prompt + vae encode + denoise (set-up, 8 small forwards, upscale, 3 full forwards) + audio + decode + rest")
    P("  the parts apart: one steady forward (small = median of forwards 2..8, full = mean of forwards 10, 11), set-up of a")
    P("  pass (its first forward less one steady forward; the full pass's holds the learned upscale), the decode's device")
    P("  part and its joining on the host (readback join + blend), time before the first forward, host load (1 min)")
    P(f"  {'arm':26s} {'seed':5s} {'small':>6s} {'full':>6s} {'set-up 1':>8s} {'set-up 2':>8s} {'dec dev':>8s} {'dec join':>8s} {'to denoise':>10s} {'load1':>6s} timed")
    for arm in ("tree", "text", "full"):
        for s in SEEDS:
            r = G["rec"].get((arm, s))
            if not r:
                continue
            st, dp = r["step_s"], r.get("decode_profile") or {}
            sm, fu = sorted(st[1:8])[3], (st[9] + st[10]) / 2
            J.setdefault("split", {})[f"{arm}-s{s}"] = {"small": sm, "full": fu, "timed": r["timed"], "load1": (r.get("host") or {}).get("load1")}
            P(f"  {LABEL[arm]:26s} {s:<5d} {sm:6.2f} {fu:6.2f} {st[0] - sm:8.2f} {st[8] - fu:8.2f} {f2(dp.get('device'), 2, 8)} "
              f"{f2((dp.get('readback_join') or 0) + (dp.get('blend') or 0) if dp else None, 2, 8)} {f2(r.get('to_denoise_s'), 2, 10)} "
              f"{f2((r.get('host') or {}).get('load1'), 0, 6)} {'yes' if r['timed'] else 'no'}")
    P("  the host was loaded during both jobs (other work on the box): the seconds are this task's own, not a speed reading")
    P("")

    # equal noise
    P("Equal start noise per seed (sha256 of every draw: request keyframe/video/audio, refine video/audio, low-res draws, hand-off noise, 22 LCM generator states, keyframe rows)")

    def noise_key(r):
        return json.dumps([r.get("noise_sha256"), r.get("lowres_noise_sha256"), [h.get("noise") for h in r.get("handoff") or []],
                           [x.get("generator") for x in r.get("lcm_steps") or []], [k.get("rows") for k in r.get("keyframe_encode") or []]], sort_keys=True)  # fmt: skip

    eq = {}
    for s in SEEDS:
        rs = {a: G["rec"].get((a, s)) for a in ("tree", "text", "full")}
        eq["tt", s] = bool(rs["tree"] and rs["text"]) and noise_key(rs["tree"]) == noise_key(rs["text"])
        eq["ft", s] = bool(rs["full"] and rs["text"]) and noise_key(rs["full"]) == noise_key(rs["text"])
        w = {a: (rs[a].get("warnings") if rs[a] else None) for a in rs}
        P(f"  s{s}: tree = text: {'yes' if eq['tt', s] else ('NO' if rs['tree'] and rs['text'] else '-')}   "
          f"full = text: {'yes' if eq['ft', s] else ('NO' if rs['full'] and rs['text'] else '-')}   warnings: " +
          ", ".join(f"{a} {'none' if w[a] == [] else w[a]}" for a in w))  # fmt: skip
    P("")

    # ---- the rule
    P("Reading by RULE-TEXTONLY.txt")
    have_ab = all(G["pf"].get((a, s, "raw")) for a in ("tree", "text") for s in SEEDS) and all(eq["tt", s] for s in SEEDS)
    q1 = {}
    if not have_ab:
        P("  question 1: CANNOT BE DECIDED (a clip of the tree request or of text-only is missing, or the noise of a pair differs)")
    else:
        dif = {f: mdet(G, "pf", "text", "raw", f) - mdet(G, "pf", "tree", "raw", f) for f in (8, 24, 120)}
        q1[1] = any(v >= 0.3 for v in dif.values()) and not any(v <= -0.3 for v in dif.values())
        P("  line 1 (head window, raw, three-seed mean, text-only less tree request at frames 8, 24, 120): "
          + ", ".join(f"{dif[f]:+.2f}" for f in (8, 24, 120)) + f"  -> {'HOLDS' if q1[1] else 'FAILS'} (needs +0.3 at one or more, -0.3 at none)")
        P("    text-only mean " + " / ".join(f2(mdet(G, 'pf', 'text', 'raw', f), 2, 4) for f in (8, 24, 120)) + ", tree request mean "
          + " / ".join(f2(mdet(G, 'pf', 'tree', 'raw', f), 2, 4) for f in (8, 24, 120)) + ", TT Console's row here "
          + " / ".join(f2(mdet(G, 'pf', 'console', 'raw', f), 2, 4) for f in (8, 24, 120)) + ", the blur rule's line 2.09 / 2.15 / 2.01")
        P("    per seed, text-only less tree request: " + "; ".join(
            f"s{s} " + " ".join(f"{det(G, 'pf', 'text', s, 'raw', f) - det(G, 'pf', 'tree', s, 'raw', f):+.2f}" for f in (8, 24, 120)) for s in SEEDS))
        r_f, r_t = fl["text"][0] / fl["tree"][0] - 1, fl["text"][1] / fl["tree"][1] - 1
        q1[2] = r_f < 0.03 and r_t < 0.03
        P(f"  line 2 (flicker, three-seed mean, text-only against tree request): fur {fl['text'][0]:.2f} against {fl['tree'][0]:.2f} ({r_f * 100:+.1f}%), "
          f"sign text {fl['text'][1]:.2f} against {fl['tree'][1]:.2f} ({r_t * 100:+.1f}%)  -> {'HOLDS' if q1[2] else 'FAILS'} (each under +3%)")
        if bg["text"] is not None and bg["tree"] is not None:
            q1[3] = bg["text"] > bg["tree"] - 0.005
            P(f"  line 3 (bgkept kept_min, three-seed mean): text-only {bg['text']:.3f} against tree request {bg['tree']:.3f}  -> {'HOLDS' if q1[3] else 'FAILS'} (not lower; under 0.005 is the same)")
        d0 = mdet(G, "pf", "text", "raw", 0) - mdet(G, "pf", "tree", "raw", 0)
        a, b = dk["text"][0], dk["tree"][0]
        if a and b:
            q1[4] = abs(d0) <= 0.1 and abs(a[0] - b[0]) <= 0.02 and abs(a[1] - b[1]) <= 2
            P(f"  line 4 (frame 0): head-window detail {mdet(G, 'pf', 'text', 'raw', 0):.2f} against {mdet(G, 'pf', 'tree', 'raw', 0):.2f} ({d0:+.2f}, within 0.1); "
              f"luma fit {a[0]:.3f} {a[1]:+.1f} against {b[0]:.3f} {b[1]:+.1f} (slope within 0.02, offset within 2)  -> {'HOLDS' if q1[4] else 'FAILS'}")
        P("  line 5 (2x crop look beside TT Console's, an AI look): in ANSWER.txt")
        reach = [mdet(G, "pf", "text", "raw", f) >= LINE[f] for f in (8, 24, 120)]
        P("  also: text-only reaches the blur rule's line 2.09 / 2.15 / 2.01 at frames 8 / 24 / 120: " + " / ".join("yes" if v else "no" for v in reach))
        P("  also: leaves flicker " + f"{fl['text'][2]:.2f} against {fl['tree'][2]:.2f}; chest fur, raw, mean, text-only less tree request: "
          + ", ".join(f"{mdet(G, 'chest', 'text', 'raw', f) - mdet(G, 'chest', 'tree', 'raw', f):+.2f}" for f in (8, 24, 120)))
    have_c = all(G["chest"].get((a, s, "raw")) for a in ("full", "text") for s in SEEDS) and all(eq["ft", s] for s in SEEDS)
    q2 = None
    if not have_c:
        P("  question 2: CANNOT BE DECIDED yet (a full-fidelity clip is missing, or the noise of a pair differs)")
    else:
        dif = {f: mdet(G, "chest", "full", "raw", f) - mdet(G, "chest", "text", "raw", f) for f in (8, 24, 120)}
        q2 = any(v >= 0.3 for v in dif.values()) and not any(v <= -0.3 for v in dif.values())
        P("  question 2 (chest fur, raw, three-seed mean, full fidelity less served switches at frames 8, 24, 120): "
          + ", ".join(f"{dif[f]:+.2f}" for f in (8, 24, 120)) + f"  -> the switches {'COST chest-fur detail' if q2 else 'do NOT cost chest-fur detail by this measure'}")
        P("    per seed: " + "; ".join(
            f"s{s} " + " ".join(f"{det(G, 'chest', 'full', s, 'raw', f) - det(G, 'chest', 'text', s, 'raw', f):+.2f}" for f in (8, 24, 120)) for s in SEEDS))
        P("    head window, same pair: " + ", ".join(f"{mdet(G, 'pf', 'full', 'raw', f) - mdet(G, 'pf', 'text', 'raw', f):+.2f}" for f in (8, 24, 120)))
    # H3
    h3 = None
    if not all(hd.get((a, s)) for a in ("tree", "text") for s in SEEDS):
        P("  H3 head drop: CANNOT BE DECIDED (a clip is missing)")
    else:
        und = [f"{a} s{s}" for a in ("tree", "text") for s in SEEDS if hd[a, s].get("undecided")]
        ducks = [s for s in SEEDS if hd["tree", s]["ducks"]]
        Dt = {s: hd["tree", s]["D"] for s in SEEDS}
        Dx = {s: hd["text", s]["D"] for s in SEEDS}
        D16x = {s: hd["text", s]["D16"] or 0 for s in SEEDS}
        no_worse = all(Dx[s] <= Dt[s] + 1 for s in SEEDS)
        if not ducks:
            h3 = "CANNOT BE DECIDED (the tree request ducks on none of seeds 42, 43, 44)"
        elif all(Dx[s] < 3 and D16x[s] < 3 for s in ducks) and no_worse:
            h3 = "REMOVES"
        elif all(Dt[s] - Dx[s] >= 3 for s in ducks) and no_worse:
            h3 = "LOWERS"
        else:
            h3 = "NO CHANGE"
        P(f"  H3 head drop, text-only against tree request: {h3}; tree request ducks on seeds {ducks or 'none'}; D tree "
          + " ".join(f"s{s} {Dt[s]}" for s in SEEDS) + "; D text-only " + " ".join(f"s{s} {Dx[s]}" for s in SEEDS)
          + "; D16 text-only " + " ".join(f"s{s} {D16x[s]}" for s in SEEDS) + (f"; UNDECIDED rows: {und}" if und else ""))
        if have_ab:
            dif = {f: mdet(G, "pf", "text", "raw", f) - mdet(G, "pf", "tree", "raw", f) for f in (8, 24, 120)}
            keep_detail = not any(v <= -0.3 for v in dif.values())
            r7 = None
            if mo["text", "mean"][0] is not None and mo["tree", "mean"][0] is not None:
                r7 = all(mo["text", "mean"][i] <= mo["tree", "mean"][i] + 0.03 for i in (0, 1)) and all(
                    mo["text", s].get(k) <= mo["tree", s].get(k) + 0.10 for s in SEEDS for k in ("120", "239"))
            P(f"    the other lines: lines 2 to 5 of question 1 ({', '.join(str(k) + (' holds' if q1.get(k) else ' fails') for k in (2, 3, 4) if k in q1)}, 5 by the look), "
              f"head-window detail not 0.3 lower at any frame: {'holds' if keep_detail else 'fails'}, R7 late motion: {'holds' if r7 else ('fails' if r7 is not None else '-')}")
    J["vbench"] = {f"{k[0]}-{k[1]}": v for k, v in vb.items()}
    J.update({"q1": q1, "q2": q2, "h3": h3, "sec": sec, "flicker": fl, "bgkept_min": bg,
              "equal_noise": {f"{k[0]}-s{k[1]}": v for k, v in eq.items()},
              "head_mean": {a: {f: mdet(G, "pf", a, "raw", f) for f in FR} for a in ("console", "tree", "text", "full")},
              "chest_mean": {a: {f: mdet(G, "chest", a, "raw", f) for f in FR} for a in ("console", "tree", "text", "full")}})  # fmt: skip
    return L, J


def main():
    R = sys.argv[1].rstrip("/")
    L, J = build(R)
    if "--json" in sys.argv:
        print(json.dumps(J, indent=1))
    else:
        print("\n".join(L))


if __name__ == "__main__":
    main()

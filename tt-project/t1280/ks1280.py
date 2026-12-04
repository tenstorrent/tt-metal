#!/usr/bin/env python
"""ks1280.py <rows|bgpairs|vblist|look|table|page> [ex4|ex2]: arm S of task #1280, CPU only.

Arm S: 4 small + 2 full forwards with the Euler step in both passes (arm) against one pass 4 as served (base) on
ErosMax (v1t) stream jobs: per seed a chain of two first+last-frame clips, 10 s, 1344x768. The rule is RULE-EULER.txt
(written before any of these clips existed, never rewritten); this file only measures by it.
 rows <case>    E1-E9 of the rule per clip and scene, seconds per clip (section 5), sound rows -> rows/rows-s-<case>.json
                and the text rows on stdout. Measured on the served export (x264 veryfast crf 17 from the lossless frames).
 bgpairs <case> the pair list for the background-stability tool (base as its 'dense' side, the arm as its 'arm' side).
 vblist [case]  the list for harness/bin/fasth3-score --list (four dimensions of E11); with a case: that scene alone.
 look <case>    pairs (base left, arm right), difference videos, join videos, head strips, join strips, detail crops.
 table          TABLE-EULER.txt with E10 (background stability rows), E11 (VBench) and the verdict per scene.
 page           index.html, each difference video under its colour video.
"""
import html
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1260"))
import measure1260 as m  # noqa: E402

L = "v1te"
RO = Path("/home/smarton/fasth3/data/t1280")
O, PIC = RO / "out" / L, RO / "frames"
X = Path("/home/smarton/fasth3/private/stream-split/euler")
COMMIT = "51a4e808fa4c"
ARMS = [("base", "f4-eu", "one pass 4 (as served)"), ("arm", "f4r2-2e", "4 small + 2 full, Euler")]
SCENES = {"ex4": ("the hedgehog (ex4)", (44, 42, 43, 45, 46)), "ex2": ("the beach bar (ex2), the camera moves in", (44, 42))}
HEADS = {("ex4", 1): (240, 328, 224, 208), ("ex4", 2): (240, 328, 224, 208),
         ("ex2", 1): (648, 96, 192, 192), ("ex2", 2): (784, 88, 208, 208)}
DET = {("ex4", 1): ("fur", (256, 464, 176, 176)), ("ex4", 2): ("fur", (256, 464, 176, 176)),
       ("ex2", 1): ("hair", (656, 96, 176, 112)), ("ex2", 2): ("hair", (800, 88, 176, 112))}
FLW = {"ex4": [("sign text", (1150, 300, 192)), ("leaves", (0, 270, 192))],
       "ex2": [("roof", (1056, 0, 192)), ("shore", (0, 288, 192))]}
FR, HF, NT = (0, 8, 24, 120), (2, 4, 8), 13
VBD = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")
QUIET_DB = -60.0  # a 50 ms block is near-silent under this RMS (set here at measure time; the rule names no level)
W601 = np.array([0.299, 0.587, 0.114], np.float32)


def name(case, tok, seed, k):
    return f"{L}-{case}fl-10-{tok}-s{seed}-c{k}"


def mp4(n):
    return X / "clips" / f"{n}.mp4"


def start(case, tok, seed, k):  # the clip's own start picture: the scene's first picture, or the arm's own c1 last frame
    if k == 1:
        return PIC / f"{case}-first.png"
    n = name(case, tok, seed, k)
    p = X / "clips" / f"{n}.start.png"
    return p if p.exists() else O / f"{n}.start.png"


def keys(case):
    return [(seed, k) for seed in SCENES[case][1] for k in (1, 2)]


def wave(n):
    f = O / f"{n}.aud.npy"
    if not f.exists():
        return None
    a = np.load(f).astype(np.float32)
    if a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
        a = a.T
    return a.reshape(a.shape[0], -1)


def db(x):
    return float(20 * math.log10(max(float(x), 1e-9)))


def sound(n, rate):
    a = wave(n)
    if a is None or not rate:
        return {"missing": True}
    mono, blk = a.mean(1), int(rate * 0.05)
    nb = len(mono) // blk
    r = np.sqrt((mono[:nb * blk].reshape(nb, blk) ** 2).mean(1))
    return {"seconds": float(len(a) / rate), "channels": int(a.shape[1]), "rms_dbfs": db(np.sqrt((a ** 2).mean())),
            "peak_dbfs": db(np.abs(a).max()), "clipped": int((np.abs(a) >= 0.999).sum()),
            "quiet_share": float((20 * np.log10(np.maximum(r, 1e-9)) < QUIET_DB).mean())}


def secs(r):
    c = m.cost(dict(r, arm="2p") if r["arm"] == "2e" else r)
    c["no_text"] = c["whole"] - c["text"]
    return c


def one(case, seed, k, tok):
    n = name(case, tok, seed, k)
    rec = json.load(open(O / f"{n}.json"))
    m.HEAD = HEADS[(case, k)]
    y8 = m.decode(mp4(n), "yuv420p")
    sy, _ = m.picture(start(case, tok, seed, k))
    sh, se = m.bands(sy)
    ys = [m.luma(y8[t]) for t in range(NT)]
    a0 = m.win(ys[0], m.HEAD)
    shf = [(0, 0)] + [m.shift(a0, ys[t]) for t in range(1, NT)]
    mv = [math.hypot(dx, dy) for dx, dy in shf]
    d = {"name": n, "frames": int(len(y8)), "shift": shf, "pulse": max(mv[1:7]) - min(mv[7:13]),
         "sink": max(0, max(dy for _, dy in shf[1:7])), "head0": float(np.abs(a0 - m.win(sy, m.HEAD)).mean()),
         "head_hair": {}, "detail": {}, "flicker": {}}
    for t in (0,) + HF:
        hh, _ = m.bands(ys[t])
        d["head_hair"][str(t)] = float(m.win(hh, m.HEAD).mean() / m.win(sh, m.HEAD).mean())
    box = DET[(case, k)][1]
    keep = {}
    for t in FR:
        f = m.luma(y8[t])
        keep[t] = f
        hh, ee = m.bands(f)
        d["detail"][str(t)] = {"hair": float(hh.mean() / sh.mean()), "edge": float(ee.mean() / se.mean()),
                               "luma": float(f.mean() - sy.mean()),
                               "win_hair": float(m.win(hh, box).mean() / m.win(sh, box).mean()),
                               "win_edge": float(m.win(ee, box).mean() / m.win(se, box).mean())}
    ly, _ = m.picture(PIC / f"{case}-last.png")
    last = m.luma(y8[-1])
    keep[-1] = last
    dl = last - ly
    d["last"] = {"psnr": float(10 * math.log10(255.0 ** 2 / max(float(np.mean(dl ** 2)), 1e-9))), "offset": float(dl.mean())}
    d["mean0"], d["mean_last"], d["start_mean"] = float(ys[0].mean()), float(last.mean()), float(sy.mean())
    d["curve"] = [float(m.luma(y8[t]).mean() - sy.mean()) for t in range(len(y8))]
    del y8
    g = m.decode(mp4(n), "gray")
    for nm, b in FLW[case]:
        d["flicker"][nm] = m.flicker(g, b)
    del g
    d["sec"] = secs(rec)
    d["sound"] = sound(n, int(rec.get("sampling_rate") or 0))
    ns = rec.get("noise_sha256") or [{}]
    d["rec"] = {"arm": rec.get("arm"), "sampler": rec.get("sampler"), "forwards": rec.get("forwards"),
                "refine_forwards": rec.get("refine_forwards"), "seed": rec.get("seed"), "chain_prev": rec.get("chain_prev"),
                "noise": (ns[0] or {}).get("video"), "misses": rec.get("program_cache_misses"), "warnings": rec.get("warnings"),
                "picture_notes": rec.get("picture_notes"), "before": rec.get("arm_renders_before_in_process"),
                "upscale_log": rec.get("upscale_log"), "prompt_sha256": rec.get("prompt_sha256"), "crc32": rec.get("crc32")}
    return d, keep


def pcc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(float(np.sqrt((a * a).sum() * (b * b).sum())), 1e-9))


def judge(case, R, void=()):
    """E1-E9 by RULE-EULER.txt (3). R: {"s44-c1": {"base": d, "arm": d}, ...}, only complete pairs."""
    E, ks = {}, sorted(R)
    live = [x for x in ks if x not in void]
    e1 = {x: ("kept" if R[x]["arm"]["pulse"] < 3 or R[x]["arm"]["pulse"] <= R[x]["base"]["pulse"] + 2 else "broken") for x in live}
    e2 = {}
    for x in live:
        a, b = R[x]["arm"]["sink"], R[x]["base"]["sink"]
        e2[x] = "kept" if a < 8 or a <= b + 3 else "broken" if a >= 10 else "open"
    E["E1"] = {"clips": e1, "ok": all(v == "kept" for v in e1.values()), "broken": [x for x, v in e1.items() if v == "broken"]}
    E["E2"] = {"clips": e2, "ok": all(v == "kept" for v in e2.values()), "broken": [x for x, v in e2.items() if v == "broken"],
               "open": [x for x, v in e2.items() if v == "open"]}

    def ratios(get, among=ks):
        return {x: get(R[x]["arm"]) / max(get(R[x]["base"]), 1e-12) for x in among}

    e3 = {t: ratios(lambda d, t=t: d["head_hair"][str(t)], live) for t in HF}
    E["E3"] = {"mean": {t: statistics.mean(v.values()) for t, v in e3.items() if v}, "min": {t: min(v.values()) for t, v in e3.items() if v},
               "ok": all(v and statistics.mean(v.values()) >= 0.90 and min(v.values()) >= 0.75 for v in e3.values())}
    e4 = {(b, t): ratios(lambda d, b=b, t=t: d["detail"][str(t)][b]) for b in ("hair", "edge") for t in FR}
    E["E4"] = {"mean": {f"{b} f{t}": statistics.mean(v.values()) for (b, t), v in e4.items()},
               "min": {f"{b} f{t}": min(v.values()) for (b, t), v in e4.items()},
               "ok": all(statistics.mean(v.values()) >= 0.90 and min(v.values()) >= 0.75 for (b, t), v in e4.items() if t != 0)}
    e5, ok5 = {}, True
    for t in FR:
        a = [abs(R[x]["arm"]["detail"][str(t)]["luma"]) for x in ks]
        b = [abs(R[x]["base"]["detail"][str(t)]["luma"]) for x in ks]
        worst = max(i - j for i, j in zip(a, b))
        e5[t] = {"arm": statistics.mean(a), "base": statistics.mean(b), "worst_further": worst}
        ok5 = ok5 and statistics.mean(a) <= statistics.mean(b) + 2.0 and worst <= 4.0
    E["E5"] = {"frames": e5, "ok": ok5}
    e6, ok6 = {}, True
    for nm, _ in FLW[case]:
        a = [R[x]["arm"]["flicker"][nm] for x in ks]
        b = [R[x]["base"]["flicker"][nm] for x in ks]
        ratio, worst = statistics.mean(a) / statistics.mean(b), max(i / j for i, j in zip(a, b))
        e6[nm] = {"arm": statistics.mean(a), "base": statistics.mean(b), "ratio": ratio, "worst": worst, "word": m.word(ratio)}
        ok6 = ok6 and ratio < 1.15 and worst < 1.50
    E["E6"] = {"windows": e6, "ok": ok6 if case == "ex4" else None}
    pa, pb = [R[x]["arm"]["last"]["psnr"] for x in ks], [R[x]["base"]["last"]["psnr"] for x in ks]
    oa, ob = [abs(R[x]["arm"]["last"]["offset"]) for x in ks], [abs(R[x]["base"]["last"]["offset"]) for x in ks]
    E["E7"] = {"psnr_arm": statistics.mean(pa), "psnr_base": statistics.mean(pb), "off_arm": statistics.mean(oa), "off_base": statistics.mean(ob),
               "ok": statistics.mean(pa) >= statistics.mean(pb) - 1.0 and statistics.mean(oa) <= statistics.mean(ob) + 2.0}
    js = {}
    for x in ks:
        if x.endswith("-c2") and x[:-1] + "1" in R:
            y = x[:-1] + "1"
            js[x[:-3]] = {a: R[x][a]["mean0"] - R[y][a]["mean_last"] for a in ("base", "arm")}
    if js:
        sa, sb = [abs(v["arm"]) for v in js.values()], [abs(v["base"]) for v in js.values()]
        E["E8"] = {"joins": js, "arm": statistics.mean(sa), "base": statistics.mean(sb), "worst_over": max(i - j for i, j in zip(sa, sb)),
                   "ok": statistics.mean(sa) <= statistics.mean(sb) + 1.0 and max(i - j for i, j in zip(sa, sb)) <= 3.0}
    else:
        E["E8"] = {"joins": {}, "ok": None}
    e9 = {}
    for kk in ("c1", "c2", "all"):
        sel = [x for x in ks if kk == "all" or x.endswith(kk)]
        if sel:
            e9[kk] = {a: {"whole": statistics.mean(R[x][a]["sec"]["whole"] for x in sel),
                          "no_text": statistics.mean(R[x][a]["sec"]["no_text"] for x in sel),
                          "footing": sorted({str(R[x][a]["sec"]["footing"]) for x in sel})} for a in ("base", "arm")}
    same = all(str(R[x]["arm"]["sec"]["footing"]) == str(R[x]["base"]["sec"]["footing"]) for x in ks)
    d_whole = e9["all"]["arm"]["whole"] - e9["all"]["base"]["whole"]
    d_nt = e9["all"]["arm"]["no_text"] - e9["all"]["base"]["no_text"]
    E["E9"] = {"means": e9, "same_footing": same, "d_whole": d_whole, "d_no_text": d_nt, "ok": (d_whole if same else d_nt) <= 0.30}
    return E


def f1(x):
    return f"{x:+.1f}"


def do_rows(case):
    words, seeds = SCENES[case]
    R, missing, keepy = {}, [], {}
    for seed, k in keys(case):
        x, pair = f"s{seed}-c{k}", {}
        for arm, tok, _ in ARMS:
            n = name(case, tok, seed, k)
            if not (mp4(n).exists() and (O / f"{n}.json").exists() and start(case, tok, seed, k).exists()):
                missing.append(n)
                continue
            pair[arm], keepy[(x, arm)] = one(case, seed, k, tok)
            print(f"measured {n}", file=sys.stderr, flush=True)
        if len(pair) == 2:
            fp = {}
            for t in list(FR) + [-1]:
                a, b = keepy[(x, "arm")][t], keepy[(x, "base")][t]
                fp[str(t)] = {"psnr": float(10 * math.log10(255.0 ** 2 / max(float(np.mean((a - b) ** 2)), 1e-9))), "pcc": pcc(a, b)}
            wa, wb = wave(pair["arm"]["name"]), wave(pair["base"]["name"])
            cos = None
            if wa is not None and wb is not None:
                nn = min(len(wa), len(wb))
                u, v = wa[:nn].ravel(), wb[:nn].ravel()
                cos = float((u * v).sum() / max(float(np.sqrt((u * u).sum() * (v * v).sum())), 1e-9))
            pair["first_pass"] = {"frames": fp, "sound_cosine": cos,
                                  "same_noise": pair["arm"]["rec"]["noise"] == pair["base"]["rec"]["noise"] and pair["arm"]["rec"]["noise"] is not None}
            R[x] = pair
        keepy.pop((x, "arm"), None), keepy.pop((x, "base"), None)
    E = judge(case, R) if R else {}
    out = {"case": case, "words": words, "seeds": list(seeds), "pairs": R, "missing": missing, "E": E}
    (X / "rows").mkdir(parents=True, exist_ok=True)
    tmp = X / "rows" / f"rows-s-{case}.tmp.json"
    tmp.write_text(json.dumps(out, default=str))
    tmp.replace(X / "rows" / f"rows-s-{case}.json")
    print(text_rows(out))


class _K(dict):
    """A dict read back from the rows json has text keys; the rows text also looks frames up by number."""
    def __getitem__(self, k):
        return dict.__getitem__(self, k if dict.__contains__(self, k) else str(k))

    def get(self, k, d=None):
        return dict.get(self, k if dict.__contains__(self, k) else str(k), d)


def _soft(v):
    if isinstance(v, dict):
        return _K({str(k): _soft(x) for k, x in v.items()})
    return [_soft(x) for x in v] if isinstance(v, (list, tuple)) else v


def text_rows(o):
    o = _soft(o)
    case, R, E = o["case"], o["pairs"], o["E"]
    ks = sorted(R, key=lambda x: (o["seeds"].index(int(x[1:x.index("-")])), x[-1]))
    T = [f"== Arm S, scene {o['words']}: arm = 4 small + 2 full forwards, Euler step in both passes; base = one pass 4 as served ==",
         f"ErosMax (v1t), first+last-frame chain clips, 10 s (243 frames), 1344x768, seeds {', '.join(map(str, o['seeds']))}; c2 starts from its own arm's c1 last frame.",
         f"Pairs measured: {len(R)} of {2 * len(o['seeds'])}." + (f" Missing clips: {', '.join(o['missing'])}." if o["missing"] else ""),
         "Measured on the served export (x264 veryfast crf 17). px: whole pixels, dy > 0 is down. luma in grey levels.", ""]
    if not R:
        return "\n".join(T + ["No pair to measure."])
    T.append("E1 pulse, E2 sink (px), per clip: base | arm | E1 | E2 | arm's (dx,dy) at frames 2, 4, 6, 8, 12 | frame 0 against the start picture in the head window (mean abs levels) base | arm")
    for x in ks:
        b, a = R[x]["base"], R[x]["arm"]
        T.append(f"  {x}: pulse {f1(b['pulse'])} | {f1(a['pulse'])}   sink {b['sink']} | {a['sink']}   E1 {E['E1']['clips'].get(x, 'void')}  E2 {E['E2']['clips'].get(x, 'void')}"
                 f"   arm shift {' '.join(str(tuple(a['shift'][t])) for t in (2, 4, 6, 8, 12))}   base shift {' '.join(str(tuple(b['shift'][t])) for t in (2, 4, 6, 8, 12))}"
                 f"   head0 {b['head0']:.1f} | {a['head0']:.1f}")
    T.append(f"  E1: {'kept on every clip' if E['E1']['ok'] else 'BROKEN on ' + ', '.join(E['E1']['broken'])}. "
             f"E2: {'kept on every clip' if E['E2']['ok'] else ('BROKEN on ' + ', '.join(E['E2']['broken']) if E['E2']['broken'] else '') + (' open on ' + ', '.join(E['E2']['open']) if E['E2']['open'] else '')}.")
    T.append("")
    T.append("E3 head hair share (window's hair band over the start picture's), arm / base, frames 2, 4, 8 (frame 0 for information)")
    for x in ks:
        b, a = R[x]["base"]["head_hair"], R[x]["arm"]["head_hair"]
        T.append(f"  {x}: " + "  ".join(f"f{t} {b[str(t)]:.2f} | {a[str(t)]:.2f} = {a[str(t)] / b[str(t)]:.2f}" for t in (0,) + HF))
    T.append("  E3 mean ratio " + ", ".join(f"f{t} {E['E3']['mean'][t]:.2f} (lowest clip {E['E3']['min'][t]:.2f})" for t in HF)
             + f": {'holds' if E['E3']['ok'] else 'FAILS'} (floor 0.90 mean, 0.75 a clip).")
    T.append("")
    T.append("E4 detail, whole frame, share of the clip's own start picture: hair base | arm, edge base | arm, at frames 0, 8, 24, 120")
    for x in ks:
        b, a = R[x]["base"]["detail"], R[x]["arm"]["detail"]
        T.append(f"  {x}: " + "  ".join(f"f{t} hair {b[str(t)]['hair']:.2f} | {a[str(t)]['hair']:.2f} edge {b[str(t)]['edge']:.2f} | {a[str(t)]['edge']:.2f}" for t in FR))
    T.append("  E4 mean of arm / base: " + ", ".join(f"{k} {v:.2f} (lowest {E['E4']['min'][k]:.2f})" for k, v in E["E4"]["mean"].items())
             + f": {'holds' if E['E4']['ok'] else 'FAILS'} (frames 8, 24, 120; floor 0.90 mean, 0.75 a clip).")
    nm = DET[(case, 1)][0]
    T.append(f"  i {nm} window hair share, arm / base at frames 8, 24, 120: " + "; ".join(
        f"{x} " + " ".join(f"{R[x]['arm']['detail'][str(t)]['win_hair'] / R[x]['base']['detail'][str(t)]['win_hair']:.2f}" for t in FR[1:]) for x in ks))
    T.append("")
    T.append("E5 luma, whole-frame mean minus the clip's own start picture's: base | arm at frames 0, 8, 24, 120")
    for x in ks:
        b, a = R[x]["base"]["detail"], R[x]["arm"]["detail"]
        T.append(f"  {x}: " + "  ".join(f"f{t} {f1(b[str(t)]['luma'])} | {f1(a[str(t)]['luma'])}" for t in FR))
    T.append("  E5 mean |luma| base | arm: " + ", ".join(f"f{t} {v['base']:.1f} | {v['arm']:.1f} (a clip at most {f1(v['worst_further'])} further)" for t, v in E["E5"]["frames"].items())
             + f": {'holds' if E['E5']['ok'] else 'FAILS'} (arm mean at most base + 2.0; no clip over 4.0 further).")
    T.append("")
    T.append("E6 still-pixel flicker, frames 24..last, 192 px windows: base | arm" + ("" if case == "ex4" else " (reported only: the camera moves, a fixed window reads motion)"))
    for x in ks:
        T.append(f"  {x}: " + "  ".join(f"{w} {R[x]['base']['flicker'][w]:.2f} | {R[x]['arm']['flicker'][w]:.2f} = {R[x]['arm']['flicker'][w] / R[x]['base']['flicker'][w]:.2f}" for w, _ in FLW[case]))
    T.append("  E6 " + ", ".join(f"{w}: mean {v['base']:.2f} | {v['arm']:.2f}, ratio {v['ratio']:.2f} ({v['word']}), worst clip {v['worst']:.2f}" for w, v in E["E6"]["windows"].items())
             + (f": {'holds' if E['E6']['ok'] else 'FAILS'} (ratio under 1.15, no clip 1.50 or more)." if case == "ex4" else ": not judged on this scene."))
    T.append("")
    T.append("E7 last frame against the scene's last picture: PSNR of Y (dB) base | arm, mean luma offset base | arm")
    for x in ks:
        b, a = R[x]["base"]["last"], R[x]["arm"]["last"]
        T.append(f"  {x}: PSNR {b['psnr']:.1f} | {a['psnr']:.1f}   offset {f1(b['offset'])} | {f1(a['offset'])}")
    e = E["E7"]
    T.append(f"  E7 mean PSNR {e['psnr_base']:.1f} | {e['psnr_arm']:.1f} dB, mean |offset| {e['off_base']:.1f} | {e['off_arm']:.1f}: {'holds' if e['ok'] else 'FAILS'} (arm not over 1.0 dB under; |offset| not over 2.0 more).")
    T.append("")
    e = E["E8"]
    T.append("E8 join step: mean luma of c2's frame 0 minus mean luma of c1's last frame, base | arm")
    if e["joins"]:
        T.append("  " + "  ".join(f"{s}: {f1(v['base'])} | {f1(v['arm'])}" for s, v in e["joins"].items()))
        T.append(f"  E8 mean |step| {e['base']:.2f} | {e['arm']:.2f}, worst join {f1(e['worst_over'])} over its base: {'holds' if e['ok'] else 'FAILS'} (arm at most base + 1.0; no join over 3.0 more).")
    else:
        T.append("  no chain with both clips in both arms: not read.")
    T.append("")
    T.append("E9 seconds per clip on blx04 (each arm's first request and its dropped warm-up clip left out)")
    T.append("  whole = text encode + picture encode + other before the first forward + forwards + outside the forwards + sound decode + video decode + residue")
    for x in ks:
        for a, lab in (("base", "base"), ("arm", "arm ")):
            c = R[x][a]["sec"]
            fw = (f"pass 1 4 x {c['fw1']:.3f} + set-up {c['set1']:.2f}, upscaler {c['up']:.2f}, pass 2 2 x {c['fw2']:.3f} + set-up {c['set2']:.2f}" if "fw1" in c
                  else f"{len(c['steps'])} x {c['fw']:.3f} + set-up {c['set']:.2f}")
            T.append(f"  {x} {lab}: whole {c['whole']:.2f} s (text encode {c['footing']}) = text {c['text']:.2f} + picture {c['pic']:.2f} + before {c['before']:.2f} + forwards {c['forwards']:.2f} [{fw}]"
                     f" + outside {c['outside']:.2f} + sound {c['sound']:.2f} + video {c['video']:.2f} + residue {c['residue']:.2f}; host load {c['load1']}")
    e = E["E9"]
    for kk, v in e["means"].items():
        T.append(f"  mean {kk}: whole base {v['base']['whole']:.2f} s | arm {v['arm']['whole']:.2f} s; text encode taken out {v['base']['no_text']:.2f} | {v['arm']['no_text']:.2f} s;"
                 f" text encode base {'/'.join(v['base']['footing'])}, arm {'/'.join(v['arm']['footing'])}")
    T.append(f"  E9 arm minus base: whole {e['d_whole']:+.2f} s, text encode taken out {e['d_no_text']:+.2f} s; footing {'the same in both arms on every clip' if e['same_footing'] else 'differs between the arms on some clip: judged with the text encode taken out'}:"
             f" {'holds' if e['ok'] else 'FAILS'} (arm at most base + 0.30 s).")
    T.append("")
    T.append(f"Sound, from each clip's own waveform: RMS dBFS base | arm, peak dBFS, samples at full scale (|x| >= 0.999), share of 50 ms blocks under {QUIET_DB:.0f} dBFS, cosine arm against base (first pass only)")
    flag = []
    for x in ks:
        b, a, c = R[x]["base"]["sound"], R[x]["arm"]["sound"], R[x]["first_pass"]["sound_cosine"]
        if b.get("missing") or a.get("missing"):
            T.append(f"  {x}: a waveform is missing")
            continue
        T.append(f"  {x}: RMS {b['rms_dbfs']:.1f} | {a['rms_dbfs']:.1f}  peak {b['peak_dbfs']:.1f} | {a['peak_dbfs']:.1f}  full scale {b['clipped']} | {a['clipped']}"
                 f"  quiet {100 * b['quiet_share']:.0f}% | {100 * a['quiet_share']:.0f}%  cosine {c:.2f}")
        if (a["clipped"] > 0 and b["clipped"] == 0) or (a["rms_dbfs"] < QUIET_DB <= b["rms_dbfs"]):
            flag.append(x)
    full = lambda side: sum(R[x][side]["sound"].get("clipped", 0) for x in ks)
    T.append("  " + (f"Named, as the rule asks: the arm has samples at full scale or goes silent where its base does not on {', '.join(flag)}"
                     f" (samples at full scale over the scene's clips: base {full('base')}, arm {full('arm')}). Section 4 of the rule has no line for it: it is given beside the verdict."
                     if flag else "The arm neither clips nor goes silent where its base does not.") + " Speech and lip sync were not judged by a listener.")
    T.append("")
    T.append("First pass only (never decides): arm against base of the same seed and clip number, PSNR dB / PCC at frames 8, 24, 120, last; start noise the same in the records")
    for x in ks:
        fp = R[x]["first_pass"]
        T.append(f"  {x}: " + "  ".join(f"f{t} {fp['frames'][t]['psnr']:.1f}/{fp['frames'][t]['pcc']:.3f}" for t in ("8", "24", "120", "-1"))
                 + f"  noise sha256 {'equal' if fp['same_noise'] else 'not equal (the small pass draws its own shape from the seed)'}")
    notes = sorted({str(w) for x in ks for a in ("base", "arm") for w in (R[x][a]["rec"].get("warnings") or [])})
    miss = sorted({f"{x} {a}: {R[x][a]['rec']['misses']}" for x in ks for a in ("base", "arm") if R[x][a]["rec"].get("misses")})
    T.append(f"Records: warnings {notes if notes else 'none'}; program cache misses on kept clips: {', '.join(miss) if miss else 'none'}.")
    return "\n".join(T)


def do_bgpairs(case):
    (X / "rows" / "bg").mkdir(parents=True, exist_ok=True)
    lines = []
    for seed, k in keys(case):
        b, a = (mp4(name(case, tok, seed, k)) for _, tok, _ in ARMS)
        if b.exists() and a.exists():
            lines.append(f"s-{case}-s{seed}-c{k} {b} {a}")
    (X / "rows" / "bg" / f"pairs-{case}.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} pairs listed")


def do_vblist(only=None):  # one scene alone -> vb-s-<case>.list (a list a running driver reads is never rewritten)
    (X / "rows" / "vb").mkdir(parents=True, exist_ok=True)
    lines = []
    for case in ([only] if only else SCENES):
        for seed, k in keys(case):
            for _, tok, _ in ARMS:
                n = name(case, tok, seed, k)
                if mp4(n).exists():
                    lines.append(f"{mp4(n)} {n} {','.join(VBD)} {X / 'rows' / 'vb' / (n + '.log')}")
    (X / "rows" / "vb" / (f"vb-s-{only}.list" if only else "vb-s.list")).write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} clips listed")


def read_bg(case):
    f = X / "rows" / "bg" / f"rows-{case}.jsonl"
    rows = [json.loads(ln) for ln in open(f) if ln.strip()] if f.exists() else []
    want = [f"s-{case}-s{seed}-c{k}" for seed, k in keys(case)]
    rows = {r["label"]: r for r in rows if r["label"] in want}
    if len(rows) < len(want):
        return {"ok": None, "text": [f"E10 background stability: {len(rows)} of {len(want)} pairs scored: not run in full."]}
    T, cnt, side = [f"E10 background stability (tool of task 990; base as the reference side), per pair: swim px a frame base | arm (arm in its own mask), camera px a frame base | arm, static share base | arm, ratio_own"], [], []
    for lab in want:
        r = rows[lab]
        d, a = r["dense"], r["arm"]
        own = a.get("own") or a
        ca, cb = own["cam_px"], d["cam_px"]
        ok = r.get("valid", True) and min(ca, cb) >= 0.5 and max(ca, cb) <= 3 * min(ca, cb)
        (cnt if ok else side).append(lab)
        ro = r.get("ratio_own")
        T.append(f"  {lab[len(case) + 3:]}: swim {d['swim_mean']:.3f} | {own['swim_mean']:.3f}  camera {cb:.2f} | {ca:.2f}  static share {d.get('static_frac', float('nan')):.2f} | {a.get('static_frac', float('nan')):.2f}"
                 f"  ratio_own {ro if ro is None else round(ro, 2)}  {'counts' if ok else 'does not count (still camera or another shot)'}")
    if not cnt:
        T.append("  E10: no counting pair (the camera is still): not judged by the sheet rule; E6 stands for the still background.")
        return {"ok": "n/a", "text": T}
    sw = [rows[x]["dense"]["swim_mean"] for x in cnt]
    cv = statistics.stdev(sw) / statistics.mean(sw) if len(sw) > 1 else 0.0
    thr = min(0.5, max(0.3, 2 * cv))
    ex = statistics.mean(rows[x]["ratio_own"] - 1 for x in cnt if rows[x].get("ratio_own") is not None)
    sb = statistics.mean(rows[x]["dense"]["static_frac"] for x in cnt)
    sa = statistics.mean(rows[x]["arm"]["static_frac"] for x in cnt)
    outside = ex > thr or (sb >= 0.15 and sa < 0.7 * sb)
    T.append(f"  E10 over {len(cnt)} counting pairs: mean ratio_own - 1 = {ex:+.2f} against a limit of {thr:.2f} (twice the base's SD/mean of {cv:.2f}, kept within 0.3..0.5);"
             f" static share base {sb:.2f}, arm {sa:.2f} (floor 0.7 x base): {'OUTSIDE: the background swims' if outside else 'inside'}."
             + (f" Not counting: {', '.join(x[len(case) + 3:] for x in side)}." if side else ""))
    return {"ok": not outside, "text": T, "excess": ex, "limit": thr}


def read_vb(case):
    S = {a: {d: [] for d in VBD} for a, _, _ in ARMS}
    n = 0
    for seed, k in keys(case):
        got = {}
        for a, tok, _ in ARMS:
            f = X / "rows" / "vb" / f"{name(case, tok, seed, k)}.log"
            vb = [ln for ln in open(f, errors="replace") if ln.startswith("VB ")] if f.exists() else []
            if vb:
                got[a] = json.loads(vb[-1][3:])
        if len(got) == 2:
            n += 1
            for a in got:
                for d in VBD:
                    v = got[a].get(d)
                    if isinstance(v, dict):
                        v = v.get("score", v.get("mean"))
                    if isinstance(v, (int, float)):
                        S[a][d].append(float(v))
    want = len(keys(case))
    if n == 0:
        return {"ok": None, "text": ["E11 VBench: not scored yet."]}
    T, ok, unsc = [f"E11 VBench on the exports, scene mean base | arm over {n} of {want} pairs"], True, []
    for d in VBD:
        if len(S["base"][d]) != n or len(S["arm"][d]) != n:
            unsc.append(d)
            continue
        b, a = statistics.mean(S["base"][d]), statistics.mean(S["arm"][d])
        lim = 0.010 if d == "imaging_quality" else 0.005
        if d == "imaging_quality" and max(a, b) > 1.5:  # reported on a 0..100 scale: the margin is of the 0..1 score
            lim *= 100
        good = a >= b - lim
        ok = ok and good
        T.append(f"  {d}: {b:.4f} | {a:.4f} ({a - b:+.4f}, margin {lim}): {'holds' if good else 'FAILS'}")
    if unsc:
        T.append(f"  not scored, does not enter: {', '.join(unsc)}")
    T.append(f"  E11: {'holds' if ok else 'FAILS'}" + ("" if n == want else f" on the {n} pairs scored so far; {want - n} pairs not scored yet"))
    return {"ok": (ok if n == want else None), "text": T}


def verdict(case):
    f = X / "rows" / f"rows-s-{case}.json"
    if not f.exists():
        return None
    o = json.load(open(f))
    lf = X / "rows" / f"look-s-{case}.json"
    look = json.load(open(lf)) if lf.exists() else {}
    if look.get("void") and o["pairs"]:
        o["E"] = judge(case, o["pairs"], tuple(look["void"]))
        o["E"] = json.loads(json.dumps(o["E"], default=str))
    E = o["E"]
    bg, vb = read_bg(case), read_vb(case)
    if not o["pairs"]:
        return {"o": o, "bg": bg, "vb": vb, "look": look, "verdict": "UNDECIDED", "why": "no pair was rendered", "fails": [], "open": ["all clips missing"]}
    fails = [k for k in ("E3", "E4", "E5", "E6", "E7", "E8", "E9") if E[k]["ok"] is False] + (["E11"] if vb["ok"] is False else [])
    opened = []
    if o["missing"]:
        opened.append("a planned clip is missing")
    if E["E2"].get("open"):
        opened.append("E2 open on " + ", ".join(E["E2"]["open"]))
    if bg["ok"] is None:
        opened.append("E10 not run")
    if vb["ok"] is None:
        opened.append("E11 not run in full")
    if look.get("E12") not in ("pass", "fail"):
        opened.append("E12 (the look) not done")
    broken = E["E1"].get("broken", []) or E["E2"].get("broken", [])
    if broken or bg["ok"] is False or look.get("E12") == "fail" or len(fails) >= 2:
        v = "MISS"
        why = "; ".join(x for x in ((f"E1 broken on {', '.join(E['E1']['broken'])}" if E["E1"].get("broken") else ""),
                                    (f"E2 broken on {', '.join(E['E2']['broken'])}" if E["E2"].get("broken") else ""),
                                    ("E10 outside" if bg["ok"] is False else ""), ("E12 fails" if look.get("E12") == "fail" else ""),
                                    (f"{' and '.join(fails)} fail" if len(fails) >= 2 else (f"{fails[0]} fails" if fails else ""))) if x)
    elif fails or opened:
        v, why = "UNDECIDED", "; ".join(([f"{fails[0]} fails (one line alone)"] if fails else []) + opened)
    else:
        v, why = "PASS", "E1 and E2 kept on every clip, E3-E11 hold, E12 passes"
    return {"o": o, "bg": bg, "vb": vb, "look": look, "verdict": v, "why": why, "fails": fails, "open": opened}


def do_table():
    T = ["TABLE-EULER: arm S of task 1280. 4 small + 2 full forwards with the Euler step in both passes (arm) against one pass 4",
         "as served (base) on ErosMax (v1t) stream jobs: chains of two first+last-frame clips, 10 s, 1344x768, same seed per pair.",
         f"Rule: RULE-EULER.txt beside this file (sha256 in RULE-EULER.sha256), written before any of these clips existed. Box blx04",
         f"(g15blx04) through its broker, tree ltx-rt {COMMIT}. Nothing was measured on a serving box. Request keys of the arm:",
         "MINIMAX_H3_LOWRES_STEPS=4 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 MINIMAX_H3_SAMPLER=euler",
         "(load time: MINIMAX_H3_LOWRES_UPSCALER=<the upscaler file>). The base sends none of them.", ""]
    for case in SCENES:
        v = verdict(case)
        if v is None:
            T += [f"== Arm S, scene {SCENES[case][0]}: not rendered or not read yet ==", ""]
            continue
        T += [f"VERDICT scene {case}: {v['verdict']} ({v['why']})."]
        T += [text_rows(v["o"]), ""] + v["bg"]["text"] + [""] + v["vb"]["text"] + [""]
        lk = v["look"]
        T += [f"E12 the look: {lk.get('E12', 'not done')}. {lk.get('text', '')}".rstrip(), ""]
    tmp = X / "TABLE-EULER.tmp"
    tmp.write_text("\n".join(T) + "\n")
    tmp.replace(X / "TABLE-EULER.txt")
    print(f"TABLE-EULER.txt: {len(T)} blocks; " + "; ".join(f"{c}: {(verdict(c) or {}).get('verdict', 'not read')}" for c in SCENES))


def strip_row(frames, label, width):
    return [m.band(width, 22, [(0, label)]), np.concatenate(frames, 1)]


def do_look(case):
    for d in ("pairs", "crops"):
        (X / d).mkdir(parents=True, exist_ok=True)
    acc = f"scale=flags={m.ACC}"
    fr = (0, 2, 4, 6, 8, 12)
    for seed in SCENES[case][1]:
        tail = {}
        for k in (1, 2):
            ns = {a: name(case, tok, seed, k) for a, tok, _ in ARMS}
            if not all(mp4(n).exists() for n in ns.values()):
                print(f"{case} s{seed} c{k}: a clip is missing, no pair")
                continue
            col = {a: m.decode(mp4(n), "rgb24", vf=acc) for a, n in ns.items()}
            n = min(len(col["base"]), len(col["arm"]))
            tag = f"{case}-s{seed}-c{k}"
            lab = m.band(1344, 22, [(0, f"{case} s{seed} c{k}: one pass 4 (as served)"), (672, "4 small + 2 full, Euler")])
            m.encode((np.concatenate([lab, np.concatenate([m.half(col["base"][t]), m.half(col["arm"][t])], 1)], 0) for t in range(n)),
                     1344, 406, X / "pairs" / f"{tag}-pair.mp4")
            # the difference video: each arm's frame minus the frame before it, x8 around mid grey (a flash, a step or a
            # swimming background shows as a bright or crawling frame), base left, arm right
            lab = m.band(1344, 22, [(0, f"{case} s{seed} c{k}: frame minus the frame before it, x8: one pass 4"), (672, "4 small + 2 full, Euler")])

            def dframe(a, t):
                if t == 0:
                    return np.full((384, 672, 3), 128, np.uint8)
                d = m.half(col[a][t]).astype(np.float32) @ W601 - m.half(col[a][t - 1]).astype(np.float32) @ W601
                return m.grey3(np.clip(128.0 + m.GAIN * d, 0, 255))

            m.encode((np.concatenate([lab, np.concatenate([dframe("base", t), dframe("arm", t)], 1)], 0) for t in range(n)),
                     1344, 406, X / "pairs" / f"{tag}-diff.mp4")
            # and the difference between the two arms, as task 1271 showed it: |base - arm| x4, luma, half size
            lab = m.band(672, 22, [(0, f"{case} s{seed} c{k}: |one pass 4 - 4+2 Euler| x4, luma")])
            m.encode((np.concatenate([lab, m.grey3(np.clip(4.0 * np.abs(m.half(col["base"][t]).astype(np.float32) @ W601
                                                                        - m.half(col["arm"][t]).astype(np.float32) @ W601), 0, 255))], 0)
                      for t in range(n)), 672, 406, X / "pairs" / f"{tag}-absdiff.mp4")
            # the head strip: start picture, then frames 0, 2, 4, 6, 8, 12; one row per arm; yellow line = window top in frame 0
            x0, y0, w, hh = HEADS[(case, k)]
            bx, by, bw, bh = max(0, x0 - 48), max(0, y0 - 48), w + 96, hh + 96
            img = [m.band(bw * (len(fr) + 1), 22, [(0, "own start picture")] + [(bw * (i + 1), f"frame {t}") for i, t in enumerate(fr)])]
            for a, tok, words in ARMS:
                _, srgb = m.picture(start(case, tok, seed, k))
                row = np.concatenate([srgb[by:by + bh, bx:bx + bw]] + [col[a][t, by:by + bh, bx:bx + bw] for t in fr], 1).copy()
                row[y0 - by, :, :] = (255, 255, 0)
                row[y0 - by + hh - 1, :, :] = (255, 255, 0)
                img += [m.band(bw * (len(fr) + 1), 22, [(0, f"{case} s{seed} c{k} {words}")]), row]
            m.save(np.concatenate(img, 0), X / "crops" / f"{tag}-head.png")
            # the detail crops at 2x: own start picture, then frames 0, 8, 24, 120; one row per arm
            nm, (fx, fy, fw, fh) = DET[(case, k)]
            img = [m.band(2 * fw * (len(FR) + 1), 22, [(0, "own start picture")] + [(2 * fw * (i + 1), f"frame {t}") for i, t in enumerate(FR)])]
            for a, tok, words in ARMS:
                _, srgb = m.picture(start(case, tok, seed, k))
                img += [m.band(2 * fw * (len(FR) + 1), 22, [(0, f"{case} s{seed} c{k} {nm} window 2x: {words}")]),
                        np.concatenate([m.big(srgb[fy:fy + fh, fx:fx + fw], 2)] + [m.big(col[a][t, fy:fy + fh, fx:fx + fw], 2) for t in FR if t < n], 1)]
            m.save(np.concatenate(img, 0), X / "crops" / f"{tag}-{nm}.png")
            if k == 1:
                tail = {a: col[a][n - 12:n].copy() for a in col}
            elif tail:
                # the join: c1's last 12 frames then c2's first 24, at 6 fps; colour above, frame-to-frame difference x8 below
                seq = {a: np.concatenate([tail[a], col[a][:24]], 0) for a in col}
                lab = m.band(1344, 22, [(0, f"{case} s{seed} join c1 -> c2 at 6 fps (c2 starts at frame 12 of this video): one pass 4"), (672, "4 small + 2 full, Euler")])

                def jframe(t):
                    top = np.concatenate([m.half(seq["base"][t]), m.half(seq["arm"][t])], 1)
                    if t == 0:
                        bot = np.full((384, 1344, 3), 128, np.uint8)
                    else:
                        bot = np.concatenate([m.grey3(np.clip(128.0 + m.GAIN * (m.half(seq[a][t]).astype(np.float32) @ W601
                                                                               - m.half(seq[a][t - 1]).astype(np.float32) @ W601), 0, 255)) for a in ("base", "arm")], 1)
                    return np.concatenate([lab, top, bot], 0)

                m.encode((jframe(t) for t in range(36)), 1344, 790, X / "pairs" / f"{case}-s{seed}-join.mp4", fps=6)
                # the join strip: whole frame at a third size, c1 frames -2, -1, then c2 frames 0, 2, 4, 8; one row per arm
                idx = [("c1 -2", 10), ("c1 -1", 11), ("c2 0", 12), ("c2 2", 14), ("c2 4", 16), ("c2 8", 20)]
                img = [m.band(448 * len(idx), 22, [(448 * i, lb) for i, (lb, _) in enumerate(idx)])]
                for a, tok, words in ARMS:
                    third = [seq[a][j].reshape(256, 3, 448, 3, 3).mean((1, 3)).astype(np.uint8) for _, j in idx]
                    img += strip_row(third, f"{case} s{seed} join: {words}", 448 * len(idx))
                # and the head window at the join, native size
                x0, y0, w, hh = HEADS[(case, 2)]
                for a, tok, words in ARMS:
                    img += strip_row([np.pad(seq[a][j][y0:y0 + hh, x0:x0 + w], ((0, 0), (0, 448 - w), (0, 0))) for _, j in idx],
                                     f"{case} s{seed} join, c2's head window: {words}", 448 * len(idx))
                m.save(np.concatenate(img, 0), X / "crops" / f"{case}-s{seed}-join.png")
            print(f"{tag}: pair, difference video, head strip and {nm} crops written ({n} frames)", flush=True)
            del col


def do_page():
    e = html.escape
    h = ["<!doctype html><meta charset=utf-8><title>ErosMax streams: 4 small + 2 full Euler against one pass 4</title>",
         "<style>body{font:14px sans-serif;margin:16px;max-width:1400px}video,img{max-width:100%;display:block;margin:4px 0}"
         "pre{background:#f4f4f4;padding:8px;overflow-x:auto;font-size:12px}h2{margin-top:32px}</style>",
         "<h1>ErosMax stream jobs: 4 small + 2 full forwards with the Euler step against one pass 4 as served</h1>",
         f"<p>Task 1280, arm S. Chains of two first+last-frame clips, 10 s (243 frames), 1344x768, same seed per pair; box blx04 through its broker, "
         f"tree ltx-rt {COMMIT}. Rule: <a href=RULE-EULER.txt>RULE-EULER.txt</a>, written before any clip. Table: <a href=TABLE-EULER.txt>TABLE-EULER.txt</a>. "
         "Videos are the served export recipe (x264 veryfast crf 17, no sharpen). In every pair the base (one pass 4) is left and the arm is right. "
         "The pair on the served start-picture recipe (8+3, LCM against Euler) is in <a href=web-8plus3/index.html>web-8plus3/</a>.</p>"]
    for case, (words, seeds) in SCENES.items():
        v = verdict(case)
        if v is None:
            h.append(f"<h2>Scene {e(words)}</h2><p>Not rendered or not read yet.</p>")
            continue
        h.append(f"<h2>Scene {e(words)}: {e(v['verdict'])}</h2><p>{e(v['why'])}.</p>")
        if v["look"].get("text"):
            h.append(f"<p>The look (E12): {e(v['look'].get('E12', 'not done'))}. {e(v['look']['text'])}</p>")
        for seed in seeds:
            for k in (1, 2):
                tag = f"{case}-s{seed}-c{k}"
                if not (X / "pairs" / f"{tag}-pair.mp4").exists():
                    h.append(f"<h3>seed {seed}, clip {k}</h3><p>Missing.</p>")
                    continue
                nm = DET[(case, k)][0]
                h.append(f"<h3>seed {seed}, clip {k}</h3><p>Colour: one pass 4 (as served) left, 4 small + 2 full Euler right.</p>"
                         f"<video controls loop muted src=pairs/{tag}-pair.mp4></video>"
                         f"<p>Difference video under it: each side's frame minus the frame before it, x8 around mid grey.</p>"
                         f"<video controls loop muted src=pairs/{tag}-diff.mp4></video>"
                         f"<p>The two arms against each other: |one pass 4 - 4+2 Euler| x4, luma (the second pass draws its own noise, so the arms differ everywhere; look for where and when).</p>"
                         f"<video controls loop muted src=pairs/{tag}-absdiff.mp4></video>"
                         "<p>Single clips with their sound: " + " ".join(f"<a href=clips/{name(case, tok, seed, k)}.mp4>{e(w)}</a>" for _, tok, w in ARMS) + "</p>"
                         f"<p>Head strip (yellow lines: the head window of frame 0).</p><img src=crops/{tag}-head.png>"
                         f"<p>{nm.capitalize()} window at 2x.</p><img src=crops/{tag}-{nm}.png>")
            if (X / "pairs" / f"{case}-s{seed}-join.mp4").exists():
                h.append(f"<h3>seed {seed}, the join c1 to c2</h3><video controls loop muted src=pairs/{case}-s{seed}-join.mp4></video><img src=crops/{case}-s{seed}-join.png>")
        h.append(f"<pre>{e(text_rows(v['o']))}\n\n{e(chr(10).join(v['bg']['text']))}\n\n{e(chr(10).join(v['vb']['text']))}</pre>")
    tmp = X / "index.tmp"
    tmp.write_text("\n".join(h) + "\n")
    tmp.replace(X / "index.html")
    print("index.html written")


if __name__ == "__main__":
    what = sys.argv[1]
    if what in ("rows", "bgpairs", "look"):
        assert sys.argv[2] in SCENES, sys.argv[2]
        {"rows": do_rows, "bgpairs": do_bgpairs, "look": do_look}[what](sys.argv[2])
    elif what == "vblist":
        assert len(sys.argv) < 3 or sys.argv[2] in SCENES, sys.argv[2]
        do_vblist(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        {"table": do_table, "page": do_page}[what]()

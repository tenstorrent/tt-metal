"""measure1400.py <command> <scene>   (task #1400; the measures of RULE-MOTION2.txt that no shared script has)

  motion <scene>   M2: mean absolute change from one frame to the next of the exported clip (grey, 224x128, area),
                   whole frame (M2w) and the fixed SUBJ window (M2s); correlation of frames 120 and 239 with frame 0.
  track <scene>    M4: detail on the DET window that moves with the subject (frames 8, 24, 120), with the shift and
                   the correlation of the match; the fixed window beside it; whole-frame luma against the start
                   picture at frames 0, 8, 24, 120.
  table <scene>    the rows of the scene from every file of the result folder, and the rule's lines.

Scenes: s1 = ex6, s2 = ex5w. Clips: <result>/clips/<scene>-<case>-10-<arm>-s<seed>-raw.mp4 (x264 veryfast crf 17
mbtree=0 from the lossless frames). Run with python -I through fasth3-cpu. Outputs are json files in the result
folder; a clip already in one is skipped.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np

R = "/home/smarton/fasth3/private/blur-textonly/motion2"
D = "/home/smarton/fasth3/data/t1400"
SEEDS = (42, 43, 44)
ARMS = ("tree", "text")
LABEL = {"tree": "tree request (key=1)", "text": "text-only (key=0)"}
M = 16
SC = {
    "s1": {"case": "ex6", "DET": (780, 240, 220, 300), "SUBJ": (230, 60, 800, 560), "DET2": (250, 130, 220, 300), "STILL": None,
           "what": "ex6: woman and white yak by a stone house, the prompt asks for a slow handheld camera orbit"},
    "s2": {"case": "ex5w", "DET": (376, 112, 184, 224), "SUBJ": (120, 112, 580, 640), "DET2": None, "STILL": (600, 16, 440, 80),
           "what": "ex5w: the Soundwave store picture of case ex5 with this task's own prompt (the customer walks out to the right)"},
}
TFR = (8, 24, 120)
LFR = (0, 8, 24, 120)


def name(scene, arm, seed):
    return f"{scene}-{SC[scene]['case']}-10-{arm}-s{seed}"


def mp4(scene, arm, seed):
    return f"{R}/clips/{name(scene, arm, seed)}-raw.mp4"


def pic(scene):
    return f"{D}/frames/{SC[scene]['case']}-first.png"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def save(path, d):
    json.dump(d, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- M2
def motion(scene):
    import cv2

    out = f"{R}/motion-{scene}.json"
    d = load(out)
    x, y, w, h = [int(round(v / 6)) for v in SC[scene]["SUBJ"]]  # 1344x768 -> 224x128
    for arm in ARMS:
        for s in SEEDS:
            n = name(scene, arm, s)
            if n in d or not os.path.exists(mp4(scene, arm, s)):
                continue
            cap = cv2.VideoCapture(mp4(scene, arm, s))
            keep, k, prev, dw, ds = {}, 0, None, [], []
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
                if prev is not None:
                    a = np.abs(g - prev)
                    dw.append(float(a.mean()))
                    ds.append(float(a[y:y + h, x:x + w].mean()))
                prev = g
                if k in (0, 120, 239):
                    keep[k] = g
                k += 1
            cap.release()
            third = len(dw) // 3
            d[n] = {"frames": k, "M2w": round(float(np.mean(dw)), 4), "M2s": round(float(np.mean(ds)), 4),
                    "M2w_thirds": [round(float(np.mean(dw[i * third:(i + 1) * third])), 3) for i in range(3)],
                    "subj_224": [x, y, w, h],
                    "corr": {str(f): round(float(np.corrcoef(keep[0].ravel(), keep[f].ravel())[0, 1]), 4) for f in (120, 239) if f in keep}}
            print("motion", n, json.dumps(d[n]), flush=True)
            save(out, d)


# ---------------------------------------------------------------- M4
def cover(img, w, h):
    from PIL import Image

    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def read_y(clip):
    """the clip's Y plane as stored and the start picture's luma in the clip's range: perframe.py's reading"""
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range",
                                   "-of", "json", clip], capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w), w, h, full


def pic_y(path, w, h, full):
    from PIL import Image

    rgb = np.asarray(cover(Image.open(path).convert("RGB"), w, h), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return yp if full else 16 + yp * 219 / 255


def down4(a):
    h, w = a.shape
    return a[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4).mean((1, 3))


def find(p4, f4, box, W, H):
    """best shift (dx, dy in px) of the DET window by zero-mean normalised correlation on the 4x box-averaged planes:
    dx over the whole width the window fits in (16 px margin), dy -48..48, both in steps of 8 px"""
    bx, by, bw, bh = box
    t = p4[by // 4:(by + bh) // 4, bx // 4:(bx + bw) // 4]
    t = t - t.mean()
    ts = math.sqrt(float((t * t).sum()))
    best = (-2.0, 0, 0)
    dx0 = -((bx - M) // 8) * 8
    for dy in range(-48, 49, 8):
        if not M <= by + dy <= H - M - bh:
            continue
        for dx in range(dx0, W - M - bw - bx + 1, 8):
            x, y = (bx + dx) // 4, (by + dy) // 4
            v = f4[y:y + t.shape[0], x:x + t.shape[1]]
            v = v - v.mean()
            vs = math.sqrt(float((v * v).sum()))
            c = float((t * v).sum()) / (ts * vs) if ts > 0 and vs > 0 else -1.0
            if c > best[0]:
                best = (c, dx, dy)
    return best


def track(scene):
    out = f"{R}/track-{scene}.json"
    d = load(out)
    box = SC[scene]["DET"]
    bx, by, bw, bh = box
    for arm in ARMS:
        for s in SEEDS:
            n = name(scene, arm, s)
            if n in d or not os.path.exists(mp4(scene, arm, s)):
                continue
            Y, w, h, full = read_y(mp4(scene, arm, s))
            assert (w, h) == (1344, 768), (w, h)
            yp = pic_y(pic(scene), w, h, full)
            p4, lp = down4(yp), lap(yp[by:by + bh, bx:bx + bw])
            row = {"frames": int(len(Y)), "box": list(box), "margin": M, "full_range": full, "tracked": {}, "fixed": {}, "luma_whole": {}}
            for f in TFR:
                yf = Y[f].astype(np.float32)
                c, dx, dy = find(p4, down4(yf), box, w, h)
                row["tracked"][str(f)] = {"dx": dx, "dy": dy, "corr": round(c, 3),
                                          "detail": round(lap(yf[by + dy:by + dy + bh, bx + dx:bx + dx + bw]) / lp, 4)}
                row["fixed"][str(f)] = round(lap(yf[by:by + bh, bx:bx + bw]) / lp, 4)
            for f in LFR:
                row["luma_whole"][str(f)] = round(float(Y[f][M:-M, M:-M].astype(np.float32).mean() - yp[M:-M, M:-M].mean()), 2)
            d[n] = row
            print("track", n, json.dumps(row["tracked"]), "fixed", json.dumps(row["fixed"]), flush=True)
            save(out, d)


# ---------------------------------------------------------------- table
def pf(scene, win, n):
    """perframe.py's output for a clip and window: {'still': %, 'flicker': f, 'detail': {frame: v}, 'luma': {frame: v}}"""
    p = f"{R}/pf/{scene}/{win}/{n}.txt"
    if not os.path.exists(p):
        return None
    out, fr = {}, []
    for ln in open(p):
        t = ln.split()
        if "flicker" in t:
            out["still"] = float(t[t.index("still") + 1].rstrip("%"))
            out["flicker"] = float(t[t.index("flicker") + 1])
        elif t[:2] == ["frame", ":"]:
            fr = [int(v) for v in t[2:]]
        elif t[:1] == ["detail:"]:
            out["detail"] = dict(zip(fr, [float(v) for v in t[1:]]))
        elif t[:2] == ["luma", ":"]:
            out["luma"] = dict(zip(fr, [float(v) for v in t[2:]]))
    return out or None


VBK = "dynamic_degree"


def vbscore(n):
    p, out = f"{R}/vb/{n}.log", None
    if not os.path.exists(p):
        return None
    for ln in open(p, errors="replace"):
        if ln.startswith("VB "):
            try:
                x = json.loads(ln[3:])
            except ValueError:
                continue
            stack = [x]
            while stack:
                v = stack.pop()
                if isinstance(v, dict):
                    for k, u in v.items():
                        if k == VBK and isinstance(u, (int, float)):
                            out = float(u)
                        else:
                            stack.append(u)
                elif isinstance(v, list):
                    stack.extend(v)
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f2(v, nd=2, w=7):
    return f"{'-':>{w}s}" if v is None else f"{v:{w}.{nd}f}"


def table(scene):
    sc = SC[scene]
    P = print
    J = {"scene": scene, "lines": {}}
    rec = {(a, s): load(f"{D}/out/{scene}/{name(scene, a, s)}.json") for a in ARMS for s in SEEDS}
    have = {k: bool(v) and os.path.exists(mp4(scene, *k)) for k, v in rec.items()}
    P(f"ROWS motion2 {scene}  ({sc['what']})")
    P("ErosMax v1t, 10 s (243 frames), 1344x768, two passes 8 small + 3 full, LCM, learned upscaler; ltx-rt 4357e651603e; blx04")
    P("arms: tree request = MINIMAX_H3_PROMPT_KEYFRAMES=1 (the start picture is also in the prompt), text-only = MINIMAX_H3_PROMPT_KEYFRAMES=0")
    P("export of every clip measured below: x264 veryfast crf 17 mbtree=0 from the lossless frames, raw (no other step), the same for both arms")
    P("no TT Console clip exists for this scene; three seeds; the look is an AI look")
    P(f"clips present: {sum(have.values())} of 6" + ("" if all(have.values()) else "  MISSING: " + " ".join(name(scene, *k) for k, v in have.items() if not v)))
    P("")

    # prompt and noise
    P("Prompt as run and equal start noise per seed (sha256 of each draw, first 12 characters)")
    eq = {}
    for s in SEEDS:
        a, b = rec["tree", s], rec["text", s]
        if not a or not b:
            P(f"  s{s}: a clip is missing")
            eq[s] = None
            continue
        na, nb = a.get("noise_sha256"), b.get("noise_sha256")
        la, lb = a.get("lowres_noise_sha256"), b.get("lowres_noise_sha256")
        ga, gb = [x.get("generator") for x in a.get("lcm_steps") or []], [x.get("generator") for x in b.get("lcm_steps") or []]
        eq[s] = bool(na) and na == nb and la == lb and ga == gb and a.get("weights") == b.get("weights") \
            and a.get("video_sigmas") == b.get("video_sigmas") and a.get("refine_video_sigmas") == b.get("refine_video_sigmas")
        dr = " ".join(f"{x['draw']}: video {str(x.get('video'))[:12]} audio {str(x.get('audio'))[:12]}" + (f" keyframe {str(x.get('keyframe'))[:12]}" if x.get("keyframe") else "")
                      for x in na or [])
        P(f"  s{s}: {'EQUAL' if eq[s] else 'DIFFERENT'} in both arms ({len(na or [])} draws, {len(la or [])} low-res draws, {len(ga)} LCM generator states, weights, sigmas)  {dr}")
        for arm, r in (("tree", a), ("text", b)):
            p = (r.get("prompt") or [{}])[0]
            P(f"       {LABEL[arm]:22s} prompt ran {p.get('ran')}, pictures in prompt {p.get('pictures_in_prompt')}, rows {p.get('rows')}, "
              f"forwards {r.get('lowres_forwards')}+{r.get('refine_forwards')}, sampler {r.get('sampler')}, prompt sha {r.get('prompt_sha256')}")
    J["equal_noise"] = eq
    P("")

    # first pass PSNR / PCC
    pr = {}
    if os.path.exists(f"{R}/pairs.jsonl"):
        for ln in open(f"{R}/pairs.jsonl"):
            if ln.strip():
                x = json.loads(ln)
                pr[x["label"]] = x
    P("First pass, text-only against the tree request from the same noise (luma of the exports): " +
      "  ".join(f"s{s} PSNR {pr[f'{scene}-s{s}']['psnr']} dB PCC {pr[f'{scene}-s{s}']['pcc']:.3f}" if f"{scene}-s{s}" in pr else f"s{s} -" for s in SEEDS))
    P("  (two different clips of one scene: these say how far apart the arms land, not which is better)")
    P("")

    # M2
    mo = load(f"{R}/motion-{scene}.json")
    P(f"M2 frame difference (grey levels a frame, 224x128 area; SUBJ window {','.join(map(str, sc['SUBJ']))} in 1344x768 units) and correlation with frame 0")
    P(f"  {'arm':22s} {'seed':5s} {'M2w':>7s} {'M2s':>7s} {'thirds of the clip (M2w)':>26s} {'corr f120':>10s} {'corr f239':>10s}")
    m2 = {}
    for arm in ARMS:
        for s in SEEDS:
            r = mo.get(name(scene, arm, s))
            if not r:
                P(f"  {LABEL[arm]:22s} {s:<5d} -")
                continue
            P(f"  {LABEL[arm]:22s} {s:<5d} {r['M2w']:7.3f} {r['M2s']:7.3f} {' / '.join('%.2f' % v for v in r['M2w_thirds']):>26s} "
              f"{f2(r['corr'].get('120'), 3, 10)} {f2(r['corr'].get('239'), 3, 10)}")
        m2[arm] = {k: mean([(mo.get(name(scene, arm, s)) or {}).get(k) for s in SEEDS]) for k in ("M2w", "M2s")}
        m2[arm]["n"] = sum(1 for s in SEEDS if name(scene, arm, s) in mo)
        P(f"  {LABEL[arm]:22s} {'mean':5s} {f2(m2[arm]['M2w'], 3)} {f2(m2[arm]['M2s'], 3)}")
    if m2["tree"]["n"] == 3 and m2["text"]["n"] == 3:
        rw, rs = m2["text"]["M2w"] / m2["tree"]["M2w"], m2["text"]["M2s"] / m2["tree"]["M2s"]
        ok = rw >= 0.8 and rs >= 0.8
        J["lines"]["b"] = ok
        P(f"  line (b): text-only / tree request = {rw:.2f} whole frame, {rs:.2f} SUBJ window (misses under 0.80): {'HOLDS' if ok else 'MISSES'}")
    else:
        J["lines"]["b"] = None
        P("  line (b): not decided, a clip is missing")
    J["M2"] = m2
    P("")

    # M4
    tr = load(f"{R}/track-{scene}.json")
    P(f"M4 detail on the DET window against the start picture's same window (perframe.py's figure: variance of the Laplacian of Y as a share of the picture's;")
    P(f"  BOX={','.join(map(str, sc['DET']))}, MARGIN=16; export as above). 'moved' = the window placed on the subject by the rule's search (shift dx,dy in px, correlation c;")
    P("  c under 0.30 = not found); 'fixed' = the window where the picture has it (perframe.py)")
    P(f"  {'arm':22s} {'seed':5s} " + " ".join(f"{'f%d moved (dx,dy c)' % f:>26s} {'fixed':>6s}" for f in TFR))
    found = {}
    for arm in ARMS:
        for s in SEEDS:
            r = tr.get(name(scene, arm, s))
            q = pf(scene, "det", name(scene, arm, s))
            if not r:
                P(f"  {LABEL[arm]:22s} {s:<5d} -")
                continue
            cells = []
            for f in TFR:
                t = r["tracked"][str(f)]
                found[arm, s, f] = t["detail"] if t["corr"] >= 0.30 else None
                fx = q["detail"].get(f) if q and q.get("detail") else r["fixed"][str(f)]
                cells.append(f"{t['detail']:6.2f} ({t['dx']:+5d},{t['dy']:+3d} {t['corr']:.2f}){'' if t['corr'] >= 0.30 else ' NF':3s} {fx:6.2f}")
            P(f"  {LABEL[arm]:22s} {s:<5d} " + " ".join(f"{c:>33s}" for c in cells))
    pairs = [(s, f) for s in SEEDS for f in TFR if found.get(("tree", s, f)) is not None and found.get(("text", s, f)) is not None]
    left = [(s, f) for s in SEEDS for f in TFR if (s, f) not in pairs]
    fixed = {arm: mean([((pf(scene, "det", name(scene, arm, s)) or {}).get("detail") or {}).get(f) for s in SEEDS for f in TFR]) for arm in ARMS}
    if len(tr) == 6:
        mv = {arm: mean([found[arm, s, f] for s, f in pairs]) for arm in ARMS}
        use = mv if len(pairs) >= 5 else fixed
        which = f"moved window, {len(pairs)} of 9 seed-frames found in both arms" if len(pairs) >= 5 else f"FIXED window (only {len(pairs)} of 9 seed-frames found in both arms)"
        if left:
            P("  left out of both arms (subject not found in one arm): " + " ".join(f"s{s} f{f}" for s, f in left))
        ok = None if use["tree"] is None or use["text"] is None else use["text"] >= use["tree"] - 0.3
        J["lines"]["d"] = ok
        J["M4"] = {"moved": mv, "fixed": fixed, "pairs": len(pairs), "read_on": "moved" if len(pairs) >= 5 else "fixed"}
        P(f"  means: moved window tree request {f2(mv['tree'], 2, 0)} text-only {f2(mv['text'], 2, 0)}; fixed window tree request {f2(fixed['tree'], 2, 0)} text-only {f2(fixed['text'], 2, 0)}")
        P(f"  line (d), read on the {which}: text-only {f2(use['text'], 2, 0)} against tree request {f2(use['tree'], 2, 0)} (misses when lower by more than 0.3): "
          f"{'not decided' if ok is None else 'HOLDS' if ok else 'MISSES'}")
    else:
        J["lines"]["d"] = None
        P("  line (d): not decided, a clip is missing")
    if sc["DET2"]:
        P(f"  second window, no line (perframe.py, BOX={','.join(map(str, sc['DET2']))}, MARGIN=16, fixed): " + "; ".join(
            f"{LABEL[arm].split(' (')[0]} " + " ".join("s%d %s" % (s, "/".join("%.2f" % ((pf(scene, 'det2', name(scene, arm, s)) or {}).get('detail') or {}).get(f, float('nan')) for f in TFR)) for s in SEEDS)
            for arm in ARMS) + "  (frames 8/24/120)")
    P("")

    # M5 flicker
    win = "still" if sc["STILL"] else "whole"
    P("M5 still-pixel flicker (perframe.py: mean |frame n+1 - frame n| on pixels that stay put, frames 24..end, grey levels; MARGIN=16; export as above)" +
      (f", BOX={','.join(map(str, sc['STILL']))} (the shop sign)" if sc["STILL"] else ", whole frame: given, no line on this scene (the camera moves)"))
    fl = {}
    for arm in ARMS:
        v = [pf(scene, win, name(scene, arm, s)) for s in SEEDS]
        fl[arm] = mean([x and x.get("flicker") for x in v])
        P(f"  {LABEL[arm]:22s} " + "  ".join(f"s{s} {f2(x and x.get('flicker'), 2, 5)} (still {f2(x and x.get('still'), 0, 3)}%)" for s, x in zip(SEEDS, v)) + f"   mean {f2(fl[arm], 3, 0)}")
    if sc["STILL"]:
        w2 = {arm: mean([(pf(scene, "whole", name(scene, arm, s)) or {}).get("flicker") for s in SEEDS]) for arm in ARMS}
        P(f"  whole frame, no line: tree request {f2(w2['tree'], 3, 0)} text-only {f2(w2['text'], 3, 0)}")
        ok = None if fl["tree"] is None or fl["text"] is None else fl["text"] < fl["tree"] * 1.03
        J["lines"]["e"] = ok
        P(f"  line (e): text-only / tree request = {f2(fl['text'] / fl['tree'] if ok is not None and fl['tree'] else None, 3, 0)} (misses at 1.03 or more): "
          f"{'not decided' if ok is None else 'HOLDS' if ok else 'MISSES'}")
    J["M5"] = fl
    P("")

    # M6 bgkept
    if scene == "s2":
        P("M6 background kept (bgkept.py kept_min: the lowest match of the background with frame 0 over the clip)")
        bg = {}
        for arm in ARMS:
            v = [load(f"{R}/bg/{name(scene, arm, s)}.json") for s in SEEDS]
            bg[arm] = mean([x.get("kept_min") for x in v])
            P(f"  {LABEL[arm]:22s} " + "  ".join(f"s{s} {f2(x.get('kept_min'), 3, 6)} (50% {f2(x.get('kept_50'), 3, 0)}, 100% {f2(x.get('kept_100'), 3, 0)})" for s, x in zip(SEEDS, v)) + f"   mean {f2(bg[arm], 3, 0)}")
        ok = None if bg["tree"] is None or bg["text"] is None else bg["text"] >= bg["tree"] - 0.05
        J["lines"]["f"] = ok
        J["M6"] = bg
        P(f"  line (f): text-only {f2(bg['text'], 3, 0)} against tree request {f2(bg['tree'], 3, 0)} (misses when lower by more than 0.05): "
          f"{'not decided' if ok is None else 'HOLDS' if ok else 'MISSES (see the look: the rule leaves it open when the customer walks on more seeds in text-only)'}")
        P("")

    # luma
    P("Luma against the start picture, grey levels (no line): whole frame mean (MARGIN=16) at frames 0 / 8 / 24 / 120, and perframe.py's still-pixel row beside it")
    for arm in ARMS:
        for s in SEEDS:
            r, q = tr.get(name(scene, arm, s)), pf(scene, "whole", name(scene, arm, s))
            P(f"  {LABEL[arm]:22s} s{s}  whole " + (" / ".join("%+5.1f" % r["luma_whole"][str(f)] for f in LFR) if r else "-") +
              "   still pixels " + (" / ".join("%+5.1f" % q["luma"][f] for f in LFR if f in q["luma"]) + f" ({q['still']:.0f}% of the frame)" if q and q.get("luma") else "-"))
    P("")

    # seconds
    P("Seconds a clip (this task's own blx04 jobs; the first clip of the process and of each arm is the warm-up and is left out of the means)")
    P(f"  {'arm':22s} {'seed':5s} {'clip':>6s} {'prompt':>7s} {'vae enc':>7s} {'8 small':>8s} {'3 full':>7s} {'denoise':>8s} {'audio':>6s} {'decode':>7s} {'rest':>6s} {'load1':>6s} timed")
    sec, parts = {}, {}
    for arm in ARMS:
        tm, sm, fu, su1, su2, oth = [], [], [], [], [], []
        for s in SEEDS:
            r = rec[arm, s]
            if not r or "render_s" not in r:
                P(f"  {LABEL[arm]:22s} {s:<5d} -")
                continue
            st, se = r["step_s"], r["sections_s"]
            rest = r["render_s"] - sum(se.values())
            P(f"  {LABEL[arm]:22s} {s:<5d} {r['render_s']:6.2f} {se['encoder']:7.2f} {se['vae_encode']:7.2f} {sum(st[:8]):8.2f} {sum(st[8:]):7.2f} "
              f"{se['denoising']:8.2f} {se['audio']:6.2f} {se['vae']:7.2f} {rest:6.2f} {f2((r.get('host') or {}).get('load1'), 0, 6)} {'yes' if r.get('timed') else 'no'}")
            if r.get("timed"):
                a, b = sorted(st[1:8])[3], (st[9] + st[10]) / 2
                tm.append(r["render_s"]); sm.append(a); fu.append(b); su1.append(st[0] - a); su2.append(st[8] - b)
                oth.append((se["encoder"], se["vae_encode"], se["denoising"] - sum(st), se["audio"], se["vae"], rest))
        sec[arm] = mean(tm)
        if tm:
            o = [mean([x[i] for x in oth]) for i in range(6)]
            parts[arm] = {"small": mean(sm), "full": mean(fu), "setup1": mean(su1), "setup2": mean(su2), "other": o, "n": len(tm)}
        P(f"  {LABEL[arm]:22s} {'mean':5s} {f2(sec[arm], 2, 6)}  (timed clips: {len(tm)})")
    for arm in ARMS:
        p = parts.get(arm)
        if not p:
            continue
        o = p["other"]
        tot = 8 * p["small"] + p["setup1"] + 3 * p["full"] + p["setup2"] + sum(o)
        P(f"  reconcile {LABEL[arm].split(' (')[0]}: 8 x {p['small']:.3f} (one small forward, median of forwards 2..8) = {8 * p['small']:.2f} + set-up of pass 1 {p['setup1']:.2f} "
          f"+ 3 x {p['full']:.3f} (one full forward, mean of forwards 10, 11) = {3 * p['full']:.2f} + set-up of pass 2 with the learned upscale {p['setup2']:.2f}")
        P(f"      + prompt {o[0]:.2f} + start-picture encode {o[1]:.2f} + denoise outside the forwards {o[2]:.2f} + audio {o[3]:.2f} + decode {o[4]:.2f} + rest {o[5]:.2f} "
          f"= {tot:.2f} s against {sec[arm]:.2f} s measured (residue {sec[arm] - tot:+.2f} s)")
    if sec.get("tree") and sec.get("text"):
        P(f"  beside task 1380 (hedgehog ex4, same shape and recipe): text-only {sec['text']:.2f} s here against 14.19 s there, tree request {sec['tree']:.2f} s here against 14.75 s there;")
        P(f"  text-only less tree request: {sec['text'] - sec['tree']:+.2f} s here, -0.56 s there. This shape has no stream target. The seconds are read from the jobs, not a speed test.")
    J["seconds"] = sec
    P("")

    # M1
    vb = {arm: [vbscore(name(scene, arm, s)) for s in SEEDS] for arm in ARMS}
    nvb = sum(1 for arm in ARMS for v in vb[arm] if v is not None)
    P(f"M1 VBench dynamic_degree (fasth3-score, 0 or 1 a clip): {nvb} of 6 scores in")
    for arm in ARMS:
        P(f"  {LABEL[arm]:22s} " + "  ".join(f"s{s} {f2(v, 0, 1)}" for s, v in zip(SEEDS, vb[arm])) + f"   mean {f2(mean(vb[arm]), 2, 0)}")
    if nvb == 6:
        ok = mean(vb["text"]) >= mean(vb["tree"]) - 0.10
        J["lines"]["a"] = ok
        P(f"  line (a): text-only {mean(vb['text']):.2f} against tree request {mean(vb['tree']):.2f} (misses when lower by more than 0.10): {'HOLDS' if ok else 'MISSES'}")
    else:
        J["lines"]["a"] = None
        P("  line (a): waits for the scores")
    J["M1"] = vb
    P("")

    # M3
    lk = load(f"{R}/look-{scene}.json")
    P("M3 the look (an AI look at stills and strips of each clip; one yes/no a clip: " +
      ("the camera moves around woman and yak, seen as the house and mountains shifting against them)" if scene == "s1"
       else "the customer leaves his place and walks across the frame to the right)"))
    if lk:
        cnt = {}
        for arm in ARMS:
            cnt[arm] = sum(1 for s in SEEDS if (lk.get(f"{arm}-s{s}") or {}).get("asked_motion"))
            for s in SEEDS:
                x = lk.get(f"{arm}-s{s}") or {}
                P(f"  {LABEL[arm]:22s} s{s}: {'yes' if x.get('asked_motion') else 'no '}  repainted or cut: {'YES' if x.get('repaint') else 'no '}  {x.get('note', '')}")
        ok = cnt["text"] >= cnt["tree"]
        J["lines"]["c"] = ok
        J["M3"] = cnt
        J["repaint"] = {arm: sum(1 for s in SEEDS if (lk.get(f"{arm}-s{s}") or {}).get("repaint")) for arm in ARMS}
        P(f"  repainted or cut (addition 1 to the rule): {J['repaint']['tree']} of 3 clips of the tree request, {J['repaint']['text']} of 3 of text-only")
        P(f"  line (c): asked motion on {cnt['text']} of 3 seeds in text-only against {cnt['tree']} of 3 in the tree request: {'HOLDS' if ok else 'MISSES'}")
        if lk.get("note"):
            P(f"  {lk['note']}")
    else:
        J["lines"]["c"] = None
        P("  line (c): the look is not written yet")
    P("")

    # verdict
    ln = J["lines"]
    if scene == "s2" and ln.get("f") is False and J.get("M3") and J["M3"]["text"] > J["M3"]["tree"]:
        ln["f"] = None
        fopen = True
    else:
        fopen = False
    bopen = ln.get("b") is False and J.get("repaint") is not None and J["repaint"]["tree"] > J["repaint"]["text"]
    if bopen:
        ln["b"] = None
    need = [k for k in ("a", "b", "c", "d", "e", "f") if k in ln]
    miss = [k for k in need if ln[k] is False]
    und = [k for k in need if ln[k] is None]
    noise_ok = all(v for v in eq.values())
    if not all(have.values()) or not noise_ok:
        verdict = "CANNOT BE DECIDED (a clip is missing or the noise of a pair differs)"
    elif miss:
        verdict = "MISSES: line " + ", ".join(f"({k})" for k in miss) + (f"; not decided: {', '.join('(%s)' % k for k in und)}" if und else "")
    elif und:
        verdict = "not decided yet: line " + ", ".join(f"({k})" for k in und) + (" (line (f) is left open by the rule: rows and pairs go to the coordinator)" if fopen else "") + \
            (" (line (b) misses as written, and addition 1 leaves it open: the look finds the tree request repainted or cut on more clips; rows and pairs go to the coordinator)" if bopen else "") + \
            "; every other line holds"
    else:
        verdict = "HOLDS: every line that applies holds"
    J["verdict"] = verdict
    P(f"Verdict by RULE-MOTION2.txt (sha256 c1afe0c03a21...) with its addition 1 (sha256 2411230eee84..., written before the first clip), scene {scene}: {verdict}")
    P("  lines: " + "  ".join(f"({k}) {'holds' if ln[k] else 'not decided' if ln[k] is None else 'MISSES'}" for k in need))
    P("Limits: three seeds; an AI look; no TT Console clip exists for this scene" + ("; the prompt of this scene is this task's own" if scene == "s2" else "") + ".")
    P(f"Pairs (tree request left, text-only right): {R}/pairs/{scene}-tree-vs-text-s42.mp4, -s43.mp4, -s44.mp4; look sheets: {R}/look/{scene}-s4*.jpg")
    save(f"{R}/table-{scene}.json", J)


def brief(scene):
    """one line of the machine rows from table-<scene>.json, for the early note (before the look and VBench)"""
    j = load(f"{R}/table-{scene}.json")
    if not j:
        sys.exit("no table yet")
    w = {True: "holds", False: "MISSES", None: "not decided"}
    m2, ln = j.get("M2") or {}, j.get("lines") or {}
    t = [f"{sum(1 for a in ARMS for s in SEEDS if os.path.exists(mp4(scene, a, s)))} of 6 clips",
         "same noise in both arms on " + "/".join(f"s{s}" for s, v in (j.get("equal_noise") or {}).items() if v) + (" (every seed)" if all((j.get("equal_noise") or {"x": 0}).values()) else " ONLY")]
    if m2.get("tree", {}).get("M2w") and m2.get("text", {}).get("M2w"):
        t.append(f"frame difference (grey levels a frame, 224x128) whole frame: tree request {m2['tree']['M2w']:.3f}, text-only {m2['text']['M2w']:.3f} "
                 f"(x{m2['text']['M2w'] / m2['tree']['M2w']:.2f}); subject window: {m2['tree']['M2s']:.3f} against {m2['text']['M2s']:.3f} "
                 f"(x{m2['text']['M2s'] / m2['tree']['M2s']:.2f}); line (b) {w[ln.get('b')]}")
    m4 = j.get("M4")
    if m4:
        u = m4[m4["read_on"]]
        t.append(f"detail on the subject window against the start picture ({m4['read_on']} window, perframe.py figure, MARGIN=16): tree request {f2(u['tree'], 2, 0)}, "
                 f"text-only {f2(u['text'], 2, 0)}; line (d) {w[ln.get('d')]}")
    if "e" in ln:
        t.append(f"sign flicker: tree request {f2(j['M5'].get('tree'), 3, 0)}, text-only {f2(j['M5'].get('text'), 3, 0)}; line (e) {w[ln['e']]}")
    if "f" in ln and j.get("M6"):
        t.append(f"background kept: tree request {f2(j['M6'].get('tree'), 3, 0)}, text-only {f2(j['M6'].get('text'), 3, 0)}; line (f) {w[ln['f']]}")
    sec = j.get("seconds") or {}
    if sec.get("tree") and sec.get("text"):
        t.append(f"seconds a clip: tree request {sec['tree']:.2f}, text-only {sec['text']:.2f}")
    print(f"ROWS motion2-early {scene} ({SC[scene]['what']}; machine rows of three seeds, export x264 veryfast crf 17 mbtree=0 raw; no TT Console clip exists for this scene): "
          + "; ".join(t) + f". The look, VBench dynamic_degree and the verdict follow. Rows: {R}/ROWS-{scene}.txt")


if __name__ == "__main__":
    {"motion": motion, "track": track, "table": table, "brief": brief}[sys.argv[1]](sys.argv[2])

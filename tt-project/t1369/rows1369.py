#!/usr/bin/env python3
"""rows1369.py euler|lcm: RULE-HOLD.txt's seven rows (with RULE-HOLD-ADD-1369.txt) for arm A, the start picture held
in the 3 full-size forwards only (MINIMAX_H3_FIRST_LATENT_HOLD=full), against the served two-pass arm of the same
sampler, same seeds, same noise, from the lossless frames of task 1369's blx04 jobs.
  euler: A = 2a against off = 2e (the rule's arms as written);  lcm: A = 2l against off = 2p (what serving sends)
  same noise  sorted start-noise sha256 list of the record equal per seed (A3); the small-pass latent's sha256 beside
  exports  measure1345.py export (serving's encoder settings): raw, raw sharpened, as served with the 8-frame fade
           (as8) and as8 sharpened
  R1 head  D and D16 (export reading) from the rows measure1369.py post wrote
  R2 fur   the chat's perframe.py (python -I, read only), BOX=100,330,320,240 MARGIN=16, frames 8 / 24 / 120
  R3 sign  still-pixel flicker on the sign text (step4d.py's window and method), raw export; beside it the same
           divided by the window's detail
  R4 backgr. t990/bgstab.py, A against off on the same seed
  R5 bright  perframe.py luma offset, whole frame, MARGIN=16, raw export
  R6 seconds render_s per seed on warm clips (A6: arm_renders_before_in_process >= 1), with the split of the clip
  R7 motion  correlation of the grey frame (224x128) with the clip's own frame 0 at frames 120 and 239, raw export
             (motion_late.py's measure)
Outside the rule, asked by the task: chest fur (BOX=270,520,120,90), still-pixel flicker in both windows (a change
counts from 3 %), bgkept.py's kept_min per clip, the head's path over frames 1..8 and the keyframe-noise rows.
parse_perframe, sign_flicker, find and the bgstab call are step4d.py's and step4h.py's (tasks 1324, 1356), copied
because those scripts run their main on import. Measures are kept per clip in rows-cache.json (a rerun reads only
new clips). Writes rows-<block>.txt and .json, and first-<block>.txt once the five seeds are in both arms.
Run: harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1369/rows1369.py lcm"""
import hashlib, json, os, re, subprocess, sys
import cv2
import numpy as np

R = "/home/smarton/fasth3/tt-metal"
X = os.environ.get("T1369_X") or "/home/smarton/fasth3/private/head-dip-rate/hold-A"
SRC = os.environ.get("T1369_SRC") or "/home/smarton/fasth3/data/t1369/out/v1t"  # T1369_X, _SRC, _ARMS: a dry test on earlier clips
PIC = "/home/smarton/fasth3/data/t1369/frames/ex4-first.png"
PERFRAME = "/home/smarton/chat-run/perframe.py"
BGKEPT = "/home/smarton/chat-run/bgkept.py"
M1345 = R + "/tt-project/t1345/measure1345.py"
BG = R + "/tt-project/t990/bgstab.py"
BOX = "100,330,320,240"
CHEST = "270,520,120,90"
SIGN = "1150,300,192,192"
CONSOLE = {8: 2.39, 24: 2.45, 120: 2.31}
TEXT = (1150, 300, 192)
FR = (8, 24, 120)
MFR = (120, 239)
KINDS = ("raw", "raw-sharp", "as8", "as8-sharp")
FIVE, TEN = (42, 43, 49, 44, 50), tuple(range(42, 52))
BLOCKS = {"euler": ("2a", "2e"), "lcm": ("2l", "2p")}
BLOCK = sys.argv[1] if len(sys.argv) > 1 else ""
if BLOCK not in BLOCKS:
    raise SystemExit(__doc__)
CAND, OFF = (os.environ.get("T1369_ARMS") or ",".join(BLOCKS[BLOCK])).split(",")
EXP = f"{X}/exports"
OUT = f"{X}/rows-{BLOCK}"
CACHE = f"{X}/rows-cache.json"
C = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def name(arm, seed):
    return f"v1t-ex4s-10-f8-{arm}-s{seed}"


def key(tag, *paths):
    return tag + "|" + "|".join(f"{os.path.basename(p)}:{os.path.getsize(p)}:{int(os.path.getmtime(p))}" for p in paths)


def keep():
    tmp = CACHE + f".{os.getpid()}.tmp"
    json.dump(C, open(tmp, "w"))
    os.replace(tmp, CACHE)


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_perframe(out):
    res, cur = {}, None
    for ln in out.splitlines():
        m = re.match(r"(\S+\.mp4) frames (\d+) still (\S+)% flicker (\S+)", ln)
        if m:
            cur = res.setdefault(m.group(1), {"still": num(m.group(3)), "flicker": num(m.group(4))})
            continue
        m = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", ln)
        if m and cur is not None:
            cur[m.group(1)] = [num(v) for v in m.group(2).split()]
    for v in res.values():
        idx = {int(f): i for i, f in enumerate(v.pop("frame", []))}
        for k in ("detail", "luma"):
            row = v.get(k, [])
            v[k] = {str(f): row[idx[f]] for f in (0,) + FR if f in idx and idx[f] < len(row)}
    return res


def perframe(clips, box):
    """{clip path: {still, flicker, detail {frame: v}, luma {frame: v}}}; box None = whole frame."""
    todo = [c for c in clips if key(f"pf{box}", c) not in C]
    if todo:
        env = dict(os.environ, MARGIN="16")
        env.pop("BOX", None)
        if box:
            env["BOX"] = box
        p = subprocess.run([sys.executable, "-I", PERFRAME, PIC] + todo, capture_output=True, text=True, env=env)
        if p.returncode:
            raise SystemExit(f"perframe rc {p.returncode}: {p.stderr[-300:]}")
        got = parse_perframe(p.stdout)
        for c in todo:
            r = got.get(c) or got.get(os.path.basename(c))
            if r is None:
                raise SystemExit(f"perframe printed no row for {c}")
            C[key(f"pf{box}", c)] = r
        keep()
    return {c: C[key(f"pf{box}", c)] for c in clips}


def sign_flicker(path):
    k = key("sign", path)
    if k not in C:
        x0, y0, s = TEXT
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale=1344:768:flags=bicubic,crop={s}:{s}:{x0}:{y0}",
                              "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True).stdout  # fmt: skip
        g = np.frombuffer(raw, np.uint8).reshape(-1, s, s).astype(np.float32)
        d = g[25:] - g[24:-1]
        d = d - d.mean((1, 2), keepdims=True)
        C[k] = float(np.abs(d).mean())
    return C[k]


def motion(path):
    k = key("motion", path)
    if k not in C:
        cap, g, n = cv2.VideoCapture(path), {}, 0
        while n <= max(MFR):
            ok, img = cap.read()
            if not ok:
                break
            if n in (0,) + MFR:
                g[n] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
            n += 1
        cap.release()
        C[k] = {str(f): float(np.corrcoef(g[0].ravel(), g[f].ravel())[0, 1]) for f in MFR if f in g}
    return C[k]


def bgkept(clips):
    todo = [c for c in clips if key("kept", c) not in C]
    if todo:
        p = subprocess.run([sys.executable, "-I", BGKEPT] + todo, capture_output=True, text=True)
        rows = []
        for ln in p.stdout.splitlines():
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
        if p.returncode or len(rows) != len(todo):
            print(f"bgkept rc {p.returncode}, {len(rows)} rows for {len(todo)} clips: {p.stderr[-300:]}", file=sys.stderr)
        else:
            for c, r in zip(todo, rows):
                C[key("kept", c)] = {k: r.get(k) for k in ("kept_50", "kept_100", "kept_min")}
            keep()
    return {c: C.get(key("kept", c), {}) for c in clips}


def find(o, k):
    if isinstance(o, dict):
        if k in o:
            return o[k]
        for v in o.values():
            r = find(v, k)
            if r is not None:
                return r
    return None


def background(pairs):
    """pairs: (label, off clip, A clip) -> {label: ratio_own}"""
    todo = [p for p in pairs if key("bg", p[1], p[2]) not in C]
    if todo:
        pf, rows = OUT + "-bg.pairs", OUT + "-bg.jsonl"
        open(pf, "w").write("".join(f"{a} {b} {c}\n" for a, b, c in todo))
        if os.path.exists(rows):
            os.remove(rows)
        p = subprocess.run([sys.executable, BG, "--pairs", pf, "--out", rows, "--viz", OUT + "-bg-viz"], capture_output=True, text=True)
        if p.returncode:
            print(f"bgstab rc {p.returncode}: {p.stderr[-400:]}", file=sys.stderr)
        got = {}
        for i, ln in enumerate(open(rows) if os.path.exists(rows) else []):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            label = next((r[k] for k in ("label", "cell", "name", "pair") if isinstance(r.get(k), str)), None)
            if label is None and i < len(todo):
                label = todo[i][0]
            got[label] = find(r, "ratio_own")
        for a, b, c in todo:
            if got.get(a) is not None:
                C[key("bg", b, c)] = got[a]
        keep()
    return {a: C.get(key("bg", b, c)) for a, b, c in pairs}


def export(n):
    want = [f"{EXP}/{n}-{k}.mp4" for k in KINDS]
    if not all(os.path.exists(p) for p in want):
        p = subprocess.run([sys.executable, "-I", M1345, "export", f"{SRC}/{n}.yuv", PIC, EXP, "--arms", "raw,as8", "--sharp"],
                           capture_output=True, text=True)  # fmt: skip
        if p.returncode:
            raise SystemExit(f"export {n} rc {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return dict(zip(KINDS, want))


def main():
    sha = hashlib.sha256(open(PERFRAME, "rb").read()).hexdigest()
    rec = lambda a, s: json.load(open(f"{SRC}/{name(a, s)}.json"))
    row = lambda a, s: json.load(open(f"{X}/rows/{name(a, s)}.json"))
    have = lambda a, s: all(os.path.exists(p) for p in (f"{SRC}/{name(a, s)}.yuv", f"{SRC}/{name(a, s)}.json", f"{X}/rows/{name(a, s)}.json"))
    noise = lambda a, s: sorted(json.dumps(n, sort_keys=True) for n in rec(a, s)["noise_sha256"])
    seeds, skipped = [], []
    for s in FIVE + tuple(x for x in TEN if x not in FIVE):
        if have(CAND, s) and have(OFF, s):
            (seeds if noise(CAND, s) == noise(OFF, s) else skipped).append(s)
    stage = "10 seeds" if set(TEN) <= set(seeds) else "5 seeds" if set(FIVE) <= set(seeds) else "part"
    T = {"block": BLOCK, "cand": CAND, "off": OFF, "seeds": seeds, "noise_differs": skipped, "stage": stage, "perframe_sha256": sha,
         "box": BOX, "margin": 16, "console": CONSOLE, "rows": {}, "holds": {}}  # fmt: skip
    L = [f"RULE-HOLD.txt with RULE-HOLD-ADD-1369.txt, task 1369, {BLOCK} block: two-pass 8 small + 3 full, arm {CAND} (start picture "
         f"held in the 3 full forwards only) against {OFF} (as served), seeds {seeds}, same noise; ErosMax v1t, hedgehog ex4, "
         f"10 s 1344x768, blx04, tree 9c0abb1b68b5",
         f"perframe.py sha256 {sha} (python -I, BOX={BOX} for the fur rows, MARGIN=16)"]  # fmt: skip
    if skipped:
        L.append(f"left out, start noise differs: {skipped}")
    if len(seeds) < 2:
        L.append("fewer than 2 seeds in both arms: OPEN")
        T["line"] = "OPEN"
        json.dump(T, open(OUT + ".json", "w"), indent=1)
        open(OUT + ".txt", "w").write("\n".join(L) + "\n")
        print(f"rows {BLOCK}: OPEN, {len(seeds)} seeds in both arms")
        return
    os.makedirs(EXP, exist_ok=True)
    ex = {(a, s): export(name(a, s)) for a in (CAND, OFF) for s in seeds}
    both = lambda f: {a: {s: f(a, s) for s in seeds} for a in (CAND, OFF)}
    mean = lambda d: float(np.mean(list(d.values())))
    fmt = lambda d, p=2: " ".join(f"{d[s]:.{p}f}" for s in seeds)
    word = lambda ok: "HOLDS" if ok else "FAILS"

    # same noise (A3) and what the hold changes in the request
    small = both(lambda a, s: (rec(a, s).get("small_latent") or {}).get("sha256"))
    same_small = [s for s in seeds if small[CAND][s] and small[CAND][s] == small[OFF][s]]
    kf = both(lambda a, s: [k.get("rows") for k in rec(a, s).get("keyframe_noise") or []])
    hold = both(lambda a, s: rec(a, s)["request_env"].get("MINIMAX_H3_FIRST_LATENT_HOLD"))
    T["same_small_latent"], T["keyframe_rows"], T["hold_env"] = same_small, kf, hold
    L.append(f"same noise: start and refine noise sha256 equal on {len(seeds)} of {len(seeds) + len(skipped)} seeds; the small-pass "
             f"latent of {CAND} equals {OFF}'s on {len(same_small)} of {len(seeds)} ({'the small pass is as served' if len(same_small) == len(seeds) else 'DIFFERS on ' + str([s for s in seeds if s not in same_small])}); "
             f"start-picture rows in the request, seed {seeds[0]}: {CAND} {kf[CAND][seeds[0]]} | {OFF} {kf[OFF][seeds[0]]}; "
             f"hold key {CAND} {hold[CAND][seeds[0]]} | {OFF} {hold[OFF][seeds[0]]}")  # fmt: skip

    # R1 head
    D = both(lambda a, s: row(a, s)["export"]["r24"]["D"])
    D16 = both(lambda a, s: row(a, s)["export"]["D16"])
    r1 = all(D[CAND][s] < 3 and D[CAND][s] <= D[OFF][s] + 1 and D16[CAND][s] < 3 for s in seeds)
    ducks = [s for s in seeds if D[OFF][s] >= 3]
    T["rows"]["R1"], T["holds"]["R1"], T["off_ducks"] = {"D": D, "D16": D16}, r1, ducks
    L.append(f"R1 head D px (export, frames 1..8), seeds {seeds}: {CAND} {fmt(D[CAND], 0)} | {OFF} {fmt(D[OFF], 0)}; D16 (frames 1..16) "
             f"{CAND} {fmt(D16[CAND], 0)} | {OFF} {fmt(D16[OFF], 0)} -> {word(r1)} (D and D16 under 3 px every seed, D not more than "
             f"1 px above off); the off clip ducks (3 px or more) on {len(ducks)} of {len(seeds)}: {ducks}")  # fmt: skip

    # R7 motion
    M = both(lambda a, s: motion(ex[(a, s)]["raw"]))
    r7, cells, worst = True, [], 0.0
    for f in MFR:
        c, o = {s: M[CAND][s][str(f)] for s in seeds}, {s: M[OFF][s][str(f)] for s in seeds}
        rise = max(c[s] - o[s] for s in seeds)
        worst = max(worst, rise)
        ok = mean(c) - mean(o) <= 0.03 and rise <= 0.10
        r7 = r7 and ok
        cells.append(f"f{f} {CAND} {mean(c):.3f} ({fmt(c)}) | {OFF} {mean(o):.3f} ({fmt(o)}), mean {mean(c) - mean(o):+.3f}, largest "
                     f"rise on a seed {rise:+.3f}")  # fmt: skip
    T["rows"]["R7"], T["holds"]["R7"] = M, r7
    L.append("R7 motion, correlation with the clip's own frame 0 (grey 224x128, raw export; higher = moved less): " + "; ".join(cells)
             + f" -> {word(r7)} (mean not more than 0.03 above off, no seed more than 0.10 above)")  # fmt: skip

    # R2 fur
    r2, T["rows"]["R2"] = True, {}
    L.append(f"R2 fur detail against the start picture, frames 8 / 24 / 120 (TT Console's row {CONSOLE[8]} / {CONSOLE[24]} / "
             f"{CONSOLE[120]}, not the line); cell: mean over the seeds (per seed)")  # fmt: skip
    pfk = {}
    for k in KINDS:
        pfk[k] = pf = perframe([ex[(a, s)][k] for a in (CAND, OFF) for s in seeds], BOX)
        d = both(lambda a, s: pf[ex[(a, s)][k]]["detail"])
        T["rows"]["R2"][k] = d
        cells, ok = [], True
        for f in FR:
            c, o = {s: d[CAND][s][str(f)] for s in seeds}, {s: d[OFF][s][str(f)] for s in seeds}
            ok = ok and mean(c) - mean(o) >= -0.05 and all(c[s] - o[s] >= -0.10 for s in seeds)
            cells.append(f"f{f} {CAND} {mean(c):.2f} ({fmt(c)}) | {OFF} {mean(o):.2f} ({fmt(o)})")
        r2 = r2 and ok
        L.append(f"  {k:9s}: " + "; ".join(cells) + f" -> {'holds' if ok else 'FAILS'}")
    T["holds"]["R2"] = r2
    L.append(f"  R2 {word(r2)} (mean not more than 0.05 below off, no seed more than 0.10 below)")

    # R3 sign
    F = both(lambda a, s: sign_flicker(ex[(a, s)]["raw"]))
    r3 = mean(F[CAND]) - mean(F[OFF]) <= 0.03
    ps = perframe([ex[(a, s)]["raw"] for a in (CAND, OFF) for s in seeds], SIGN)
    sd = both(lambda a, s: float(np.mean([ps[ex[(a, s)]["raw"]]["detail"][str(f)] for f in (24, 120)])))
    per = both(lambda a, s: F[a][s] / sd[a][s] if sd[a][s] else float("nan"))
    T["rows"]["R3"], T["holds"]["R3"] = {"flicker": F, "window_detail": sd, "flicker_per_detail": per}, r3
    L.append(f"R3 sign-text flicker, grey levels (raw export, frames 24 to the end): {CAND} {mean(F[CAND]):.3f} ({fmt(F[CAND], 3)}) | "
             f"{OFF} {mean(F[OFF]):.3f} ({fmt(F[OFF], 3)}) -> {word(r3)} (mean not more than 0.03 above off); divided by the "
             f"window's detail (perframe, frames 24 and 120): {CAND} {mean(per[CAND]):.3f} | {OFF} {mean(per[OFF]):.3f}")  # fmt: skip

    # R4 background
    bg = background([(f"{CAND}-s{s}", ex[(OFF, s)]["raw"], ex[(CAND, s)]["raw"]) for s in seeds])
    B = {s: bg.get(f"{CAND}-s{s}") for s in seeds}
    r4 = all(B[s] is not None and B[s] <= 1.15 for s in seeds)
    T["rows"]["R4"], T["holds"]["R4"] = B, r4
    L.append(f"R4 background (bgstab.py ratio_own, {CAND} against {OFF}): " + " ".join("none" if B[s] is None else f"{B[s]:.3f}" for s in seeds)
             + f" -> {word(r4)} (at most 1.15 every seed)")  # fmt: skip

    # R5 brightness
    pw = perframe([ex[(a, s)]["raw"] for a in (CAND, OFF) for s in seeds], None)
    Y = both(lambda a, s: pw[ex[(a, s)]["raw"]]["luma"])
    T["rows"]["R5"], r5, cells = Y, True, []
    for f in FR:
        c, o = {s: Y[CAND][s][str(f)] for s in seeds}, {s: Y[OFF][s][str(f)] for s in seeds}
        r5 = r5 and abs(mean(c) - mean(o)) <= 1.0
        cells.append(f"f{f} {CAND} {mean(c):+.1f} | {OFF} {mean(o):+.1f}")
    T["holds"]["R5"] = r5
    L.append("R5 brightness against the start picture, grey levels (whole frame, raw export): " + "; ".join(cells)
             + f" -> {word(r5)} (mean within 1.0 of off at each frame)")  # fmt: skip

    # R6 seconds (A6: per seed, warm clips only) and the split of the clip
    sec = both(lambda a, s: row(a, s)["seconds"])
    warm = both(lambda a, s: (rec(a, s).get("arm_renders_before_in_process") or 0) >= 1)
    ws = [s for s in seeds if warm[CAND][s] and warm[OFF][s]]
    S = both(lambda a, s: sec[a][s]["render_s"])
    part = lambda f: {a: float(np.mean([f(sec[a][s]) for s in ws])) if ws else float("nan") for a in (CAND, OFF)}
    sm, fu = part(lambda q: sum(q["step_s"][:8])), part(lambda q: sum(q["step_s"][8:]))
    up, res = part(lambda q: q.get("upscaler_s") or 0.0), part(lambda q: q.get("residue_s") or 0.0)
    # the upscaler runs inside the first full forward's step time; the denoise section holds a little beyond its steps
    dn = part(lambda q: q["sections_s"]["denoising"] - sum(q["step_s"]))
    steady = part(lambda q: float(np.mean(q["step_s"][9:])))
    setup = part(lambda q: q["step_s"][8] - float(np.mean(q["step_s"][9:])) - (q.get("upscaler_s") or 0.0))
    st = {k: part(lambda q, k=k: q["sections_s"][k]) for k in ("encoder", "vae_encode", "audio", "vae")}
    tot = part(lambda q: q["render_s"])
    load = both(lambda a, s: rec(a, s).get("host", {}).get("load1", float("nan")))
    r6 = bool(ws) and all(S[CAND][s] - S[OFF][s] <= 0.20 for s in ws)
    T["rows"]["R6"] = {"render_s": S, "warm_seeds": ws, "small_forwards_s": sm, "full_forwards_s": fu, "upscaler_s": up, "stages_s": st,
                       "residue_s": res, "denoise_rest_s": dn, "steady_full_forward_s": steady, "full_setup_s": setup, "mean_render_s": tot, "load1": load}  # fmt: skip
    T["holds"]["R6"] = r6
    L.append(f"R6 seconds a clip (render_s, this job's own; warm clips: seeds {ws}): {CAND} {tot[CAND]:.2f} | {OFF} {tot[OFF]:.2f}, "
             f"{tot[CAND] - tot[OFF]:+.2f} s in the mean; per seed {CAND} {fmt(S[CAND])} | {OFF} {fmt(S[OFF])}; largest rise on a warm seed "
             f"{max([S[CAND][s] - S[OFF][s] for s in ws], default=float('nan')):+.2f} s -> {word(r6)} (at most 0.20 s above off on every warm seed)")  # fmt: skip
    for a in (CAND, OFF):
        stages = sum(st[k][a] for k in st)
        L.append(f"  {a} clip split, mean of the warm clips: 8 small forwards {sm[a]:.2f} + 3 full forwards {fu[a]:.2f} (3 x {steady[a]:.3f} "
                 f"+ upscaler {up[a]:.2f} + set-up {setup[a]:.2f}, both in the first one) + rest of the denoise loop {dn[a]:.2f} "
                 f"+ stages {stages:.2f} (text {st['encoder'][a]:.2f}, picture encode {st['vae_encode'][a]:.2f}, sound {st['audio'][a]:.2f}, "
                 f"decode {st['vae'][a]:.2f}) + not assigned {res[a]:.2f} = {sm[a] + fu[a] + dn[a] + stages + res[a]:.2f} of {tot[a]:.2f} s; "
                 f"host load {fmt(load[a], 0)}")  # fmt: skip
    L.append(f"  what the held rows cost: a steady full forward {steady[CAND] - steady[OFF]:+.3f} s (x 3 = {3 * (steady[CAND] - steady[OFF]):+.2f} s), "
             f"the first full forward's set-up {setup[CAND] - setup[OFF]:+.2f} s, the upscaler {up[CAND] - up[OFF]:+.2f} s, "
             f"the 8 small forwards {sm[CAND] - sm[OFF]:+.2f} s (as served in both arms: timing noise)")  # fmt: skip

    T["line"] = "HOLD" if all(T["holds"].values()) else "DO NOT HOLD"
    L.append(f"the seven rows {T['line']} on seeds {seeds} ({', '.join(k + (' ok' if v else ' fails') for k, v in sorted(T['holds'].items()))})")
    if not r1:
        verdict = "R1 fails: arm A is closed (the head still ducks, or ducks more than off)"
    elif not r7:
        verdict = "not recommended because: the clip moves less"
    elif stage == "5 seeds":
        verdict = "R1 and R7 hold: arm A goes on to seeds 42..51"
    elif stage == "10 seeds":
        verdict = ("all seven rows hold on 10 of 10: VBench next" if T["line"] == "HOLD" else "a row fails on 10 seeds: no landing")
    else:
        verdict = "seeds missing: open"
    if BLOCK == "lcm" and len(ducks) < 2:
        verdict += f"; A2: the off clip ducks on only {len(ducks)} of {len(seeds)} seeds under LCM, so R1 cannot show a removed dip here and the Euler rows carry the R1 reading"
    T["verdict"] = verdict
    L.append(f"verdict by the rule, {stage}: {verdict}")

    # outside the rule, asked by the task
    pc = perframe([ex[(a, s)]["raw"] for a in (CAND, OFF) for s in seeds], CHEST)
    ch = both(lambda a, s: pc[ex[(a, s)]["raw"]]["detail"])
    T["chest"] = ch
    L.append("outside the rule: chest fur detail (BOX=" + CHEST + ", raw export), frames 8 / 24 / 120: " + "; ".join(
        f"f{f} {CAND} {np.mean([ch[CAND][s][str(f)] for s in seeds]):.2f} | {OFF} {np.mean([ch[OFF][s][str(f)] for s in seeds]):.2f}" for f in FR))
    T["flicker"] = {}
    for label, pf in (("head fur window", pfk["raw"]), ("chest fur window", pc), ("whole frame", pw)):
        fl = both(lambda a, s: pf[ex[(a, s)]["raw"]]["flicker"])
        T["flicker"][label] = fl
        chg = (mean(fl[CAND]) / mean(fl[OFF]) - 1) * 100 if mean(fl[OFF]) else float("nan")
        L.append(f"  still-pixel flicker, {label} (perframe, raw export): {CAND} {mean(fl[CAND]):.3f} ({fmt(fl[CAND], 3)}) | {OFF} "
                 f"{mean(fl[OFF]):.3f} ({fmt(fl[OFF], 3)}): {chg:+.1f} % ({'a change' if abs(chg) >= 3 else 'no change'}: it counts from 3 %)")  # fmt: skip
    dch = {f: (np.mean([T['rows']['R2']['raw'][CAND][s][str(f)] for s in seeds]) / np.mean([T['rows']['R2']['raw'][OFF][s][str(f)] for s in seeds]) - 1) * 100 for f in FR}
    L.append("  head fur detail change, raw export: " + ", ".join(f"f{f} {dch[f]:+.1f} %" for f in FR) + " (a change counts from 3 %)")
    kp = bgkept([ex[(a, s)]["raw"] for a in (CAND, OFF) for s in seeds])
    K = both(lambda a, s: kp[ex[(a, s)]["raw"]].get("kept_min"))
    T["kept_min"] = K
    kf_ = lambda d: " ".join("none" if d[s] is None else f"{d[s]:.2f}" for s in seeds)
    L.append(f"  background kept (bgkept.py kept_min, raw export; near 0 = repainted): {CAND} {kf_(K[CAND])} | {OFF} {kf_(K[OFF])}")
    L.append("  the head's path, frames 1..8 (dx,dy px against frame 0, export; + is down)")
    for a in (CAND, OFF):
        for s in seeds:
            sh = row(a, s)["export"]["r24"]["shift"]
            L.append(f"    {a} seed {s}: " + " ".join(f"{f}:({sh[str(f)][0]:+d},{sh[str(f)][1]:+d})" for f in range(1, 9)))
    keep()
    json.dump(T, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    if stage in ("5 seeds", "10 seeds"):
        m7 = {f: (np.mean([M[CAND][s][str(f)] for s in seeds]), np.mean([M[OFF][s][str(f)] for s in seeds])) for f in MFR}
        first = (f"{BLOCK} block ({'what serving sends' if BLOCK == 'lcm' else 'the rule as written'}), arm A (start picture held in the 3 "
                 f"full forwards only) against as served, seeds {' '.join(map(str, seeds))}, same noise per seed. Head drop D px: A "
                 f"{fmt(D[CAND], 0)} | served {fmt(D[OFF], 0)} (R1 {word(r1)}; the served clip ducks on {len(ducks)} of {len(seeds)}). Motion "
                 f"(correlation with frame 0, higher = moved less): frame 120 A {m7[120][0]:.3f} | served {m7[120][1]:.3f}, frame 239 A "
                 f"{m7[239][0]:.3f} | served {m7[239][1]:.3f}, largest rise on a seed {worst:+.3f} (R7 {word(r7)}). Fur R2 {word(r2)}, sign "
                 f"R3 {word(r3)}, background R4 {word(r4)}, brightness R5 {word(r5)}, seconds R6 {word(r6)}: A {tot[CAND]:.2f} s | served "
                 f"{tot[OFF]:.2f} s a clip. Verdict by the rule, {stage}: {verdict}.")  # fmt: skip
        open(f"{X}/first-{BLOCK}.txt", "w").write(first + "\n")
    print("\n".join(L))
    print(f"rows {BLOCK} {stage}: {T['line']}; R1 {word(r1)}, R7 {word(r7)}; {verdict}")


main()

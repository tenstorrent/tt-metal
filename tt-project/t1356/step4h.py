#!/usr/bin/env python3
"""step4h.py [CAND]: RULE-INPUT.txt part 2's six rows for a two-pass candidate arm (default 2h: first latent held)
against the served two-pass arm (2e), same seeds, same noise, from the lossless frames of task 1356's job.
  exports  measure1345.py export (serving's encoder settings): raw, raw sharpened (unsharp=5:5:0.5:5:5:0), as served
           with the 8-frame fade (as8) and as8 sharpened; the rule's R2 line is applied to all four
  R1 head  D (export) from the rows measure1356.py wrote
  R2 fur   the chat's perframe.py (python -I, read-only), BOX=100,330,320,240 MARGIN=16, frames 8 / 24 / 120
  R3 sign  still-pixel flicker on the sign text (step4d.py's window and method), raw export
  R4 backgr. t990/bgstab.py, candidate against off on the same seed
  R5 bright  perframe.py luma offset, whole frame, MARGIN=16, raw export
  R6 seconds render_s of the job's records (warm clips)
parse_perframe, sign_flicker, find and the bgstab call are step4d.py's (task 1324), copied here because that script
runs its own main on import. Outside the rule, printed beside: the head's path over frames 1..8 (does the hold
freeze the start) and measure1345's stale row. Writes rows/step4h-<cand>.json and .txt in the private input folder.
Run: harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1356/step4h.py 2h"""
import hashlib, json, os, re, subprocess, sys
import numpy as np

R = "/home/smarton/fasth3/tt-metal"
X = "/home/smarton/fasth3/private/head-dip-rate/input"
SRC = "/home/smarton/fasth3/data/t1356/out/v1t"
PIC = "/home/smarton/fasth3/data/t1356/frames/ex4-first.png"
PERFRAME = "/home/smarton/chat-run/perframe.py"
M1345 = R + "/tt-project/t1345/measure1345.py"
BG = R + "/tt-project/t990/bgstab.py"
BOX = "100,330,320,240"
CONSOLE = {8: 2.39, 24: 2.45, 120: 2.31}
TEXT = (1150, 300, 192)
FR = (8, 24, 120)
KINDS = ("raw", "raw-sharp", "as8", "as8-sharp")
CAND, OFF = (sys.argv[1] if len(sys.argv) > 1 else "2h"), "2e"
EXP = X + "/clips-2p"
OUT = f"{X}/rows/step4h-{CAND}"


def name(arm, seed):
    return f"v1t-ex4s-10-f8-{arm}-s{seed}"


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
            v[k] = {f: row[idx[f]] for f in (0,) + FR if f in idx and idx[f] < len(row)}
    return res


def perframe(clips, box):
    env = dict(os.environ, MARGIN="16")
    env.pop("BOX", None)
    if box:
        env["BOX"] = BOX
    p = subprocess.run([sys.executable, "-I", PERFRAME, PIC] + clips, capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(f"perframe rc {p.returncode}: {p.stderr[-300:]}")
    return parse_perframe(p.stdout)


def sign_flicker(path):
    x0, y0, s = TEXT
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf",
                          f"scale=1344:768:flags=bicubic,crop={s}:{s}:{x0}:{y0}", "-f", "rawvideo", "-pix_fmt", "gray",
                          "pipe:1"], capture_output=True).stdout
    g = np.frombuffer(raw, np.uint8).reshape(-1, s, s).astype(np.float32)
    d = g[25:] - g[24:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


def background(pairs):
    pf, rows = OUT + "-bg.pairs", OUT + "-bg.jsonl"
    open(pf, "w").write("".join(f"{a} {b} {c}\n" for a, b, c in pairs))
    if os.path.exists(rows):
        os.remove(rows)
    p = subprocess.run([sys.executable, BG, "--pairs", pf, "--out", rows, "--viz", OUT + "-bg-viz"],
                       capture_output=True, text=True)
    if p.returncode:
        print(f"bgstab rc {p.returncode}: {p.stderr[-400:]}", file=sys.stderr)
    res = {}
    for i, ln in enumerate(open(rows) if os.path.exists(rows) else []):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        label = next((r[k] for k in ("label", "cell", "name", "pair") if isinstance(r.get(k), str)), None)
        if label is None and i < len(pairs):
            label = pairs[i][0]
        res[label] = find(r, "ratio_own")
    return res


def export(n):
    want = [f"{EXP}/{n}-{k}.mp4" for k in KINDS]
    if not all(os.path.exists(p) for p in want):
        p = subprocess.run([sys.executable, "-I", M1345, "export", f"{SRC}/{n}.yuv", PIC, EXP, "--arms", "raw,as8",
                            "--sharp"], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"export {n} rc {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return dict(zip(KINDS, want))


def main():
    sha = hashlib.sha256(open(PERFRAME, "rb").read()).hexdigest()
    rec = lambda a, s: json.load(open(f"{SRC}/{name(a, s)}.json"))
    row = lambda a, s: json.load(open(f"{X}/rows/{name(a, s)}.json"))
    have = lambda a, s: all(os.path.exists(p) for p in (f"{SRC}/{name(a, s)}.yuv", f"{SRC}/{name(a, s)}.json",
                                                        f"{X}/rows/{name(a, s)}.json"))
    seeds, skipped = [], []
    for s in (44, 42, 43):
        if not (have(CAND, s) and have(OFF, s)):
            continue
        (seeds if rec(CAND, s)["noise_sha256"] == rec(OFF, s)["noise_sha256"] else skipped).append(s)
    T = {"cand": CAND, "off": OFF, "seeds": seeds, "noise_differs": skipped, "perframe_sha256": sha, "box": BOX,
         "margin": 16, "console": CONSOLE, "rows": {}, "holds": {}}
    L = [f"RULE-INPUT.txt part 2, task 1356: two-pass 8 small + 3 full, Euler, arm {CAND} against {OFF} (as served), "
         f"seeds {seeds}, same noise; ErosMax v1t, hedgehog ex4, 10 s 1344x768, blx04",
         f"perframe.py sha256 {sha} (python -I, BOX={BOX} for the fur rows, MARGIN=16)"]
    if skipped:
        L.append(f"left out, start noise differs: {skipped}")
    if len(seeds) < 2:
        L.append(f"fewer than 2 seeds in both arms: OPEN, no landing")
        T["line"] = "OPEN"
        json.dump(T, open(OUT + ".json", "w"), indent=1)
        open(OUT + ".txt", "w").write("\n".join(L) + "\n")
        print("\n".join(L))
        return
    os.makedirs(EXP, exist_ok=True)
    ex = {(a, s): export(name(a, s)) for a in (CAND, OFF) for s in seeds}
    both = lambda f: {a: {s: f(a, s) for s in seeds} for a in (CAND, OFF)}
    mean = lambda d: float(np.mean(list(d.values())))
    fmt = lambda d, p=2: " ".join(f"{d[s]:.{p}f}" for s in seeds)

    # R1 head
    D = both(lambda a, s: row(a, s)["export"]["r24"]["D"])
    r1 = all(D[CAND][s] < 3 and D[CAND][s] <= D[OFF][s] + 1 for s in seeds)
    T["rows"]["R1"], T["holds"]["R1"] = D, r1
    L.append(f"R1 head D px (export), seeds {seeds}: {CAND} {fmt(D[CAND], 0)} | {OFF} {fmt(D[OFF], 0)} -> "
             f"{'HOLDS' if r1 else 'FAILS'} (under 3 px every seed, not more than 1 px above off)")

    # R2 fur
    r2, T["rows"]["R2"] = True, {}
    L.append(f"R2 fur detail against the start picture, frames 8 / 24 / 120 (TT Console's row "
             f"{CONSOLE[8]} / {CONSOLE[24]} / {CONSOLE[120]}, not the line); cell: mean over the seeds (per seed)")
    for k in KINDS:
        pf = perframe([ex[(a, s)][k] for a in (CAND, OFF) for s in seeds], True)
        d = both(lambda a, s: pf[os.path.basename(ex[(a, s)][k])]["detail"])
        T["rows"]["R2"][k] = d
        cells, ok = [], True
        for f in FR:
            c, o = {s: d[CAND][s][f] for s in seeds}, {s: d[OFF][s][f] for s in seeds}
            ok = ok and mean(c) - mean(o) >= -0.05 and all(c[s] - o[s] >= -0.10 for s in seeds)
            cells.append(f"f{f} {CAND} {mean(c):.2f} ({fmt(c)}) | {OFF} {mean(o):.2f} ({fmt(o)})")
        r2 = r2 and ok
        L.append(f"  {k:9s}: " + "; ".join(cells) + f" -> {'holds' if ok else 'FAILS'}")
    T["holds"]["R2"] = r2
    L.append(f"  R2 {'HOLDS' if r2 else 'FAILS'} (mean not more than 0.05 below off, no seed more than 0.10 below)")

    # R3 sign
    F = both(lambda a, s: sign_flicker(ex[(a, s)]["raw"]))
    r3 = mean(F[CAND]) - mean(F[OFF]) <= 0.03
    T["rows"]["R3"], T["holds"]["R3"] = F, r3
    L.append(f"R3 sign-text flicker, grey levels (raw export, frames 24 to the end): {CAND} {mean(F[CAND]):.3f} "
             f"({fmt(F[CAND], 3)}) | {OFF} {mean(F[OFF]):.3f} ({fmt(F[OFF], 3)}) -> {'HOLDS' if r3 else 'FAILS'} "
             f"(mean not more than 0.03 above off)")

    # R4 background
    bg = background([(f"{CAND}-s{s}", ex[(OFF, s)]["raw"], ex[(CAND, s)]["raw"]) for s in seeds])
    B = {s: bg.get(f"{CAND}-s{s}") for s in seeds}
    r4 = all(B[s] is not None and B[s] <= 1.15 for s in seeds)
    T["rows"]["R4"], T["holds"]["R4"] = B, r4
    L.append(f"R4 background (bgstab.py ratio_own, {CAND} against {OFF}): "
             + " ".join("none" if B[s] is None else f"{B[s]:.3f}" for s in seeds)
             + f" -> {'HOLDS' if r4 else 'FAILS'} (at most 1.15 every seed)")

    # R5 brightness
    pf = perframe([ex[(a, s)]["raw"] for a in (CAND, OFF) for s in seeds], False)
    Y = both(lambda a, s: pf[os.path.basename(ex[(a, s)]["raw"])]["luma"])
    T["rows"]["R5"], r5, cells = Y, True, []
    for f in FR:
        c, o = {s: Y[CAND][s][f] for s in seeds}, {s: Y[OFF][s][f] for s in seeds}
        r5 = r5 and abs(mean(c) - mean(o)) <= 1.0
        cells.append(f"f{f} {CAND} {mean(c):+.1f} | {OFF} {mean(o):+.1f}")
    T["holds"]["R5"] = r5
    L.append("R5 brightness against the start picture, grey levels (whole frame, raw export): " + "; ".join(cells)
             + f" -> {'HOLDS' if r5 else 'FAILS'} (mean within 1.0 of off at each frame)")

    # R6 seconds
    S = both(lambda a, s: rec(a, s)["render_s"])
    fw = both(lambda a, s: sum(rec(a, s)["step_s"]))
    warm = both(lambda a, s: bool(rec(a, s).get("timed")) and not rec(a, s).get("warmup"))
    load = both(lambda a, s: rec(a, s).get("host", {}).get("load1", float("nan")))
    r6 = all(S[CAND][s] - S[OFF][s] <= 0.10 for s in seeds)  # the rule: on every seed measured in both arms
    T["rows"]["R6"], T["holds"]["R6"] = {"render_s": S, "forwards_s": fw, "warm": warm, "load1": load}, r6
    L.append(f"R6 seconds a clip (render_s, the job's own): {CAND} {mean(S[CAND]):.2f} ({fmt(S[CAND])}) | {OFF} "
             f"{mean(S[OFF]):.2f} ({fmt(S[OFF])}); the 11 forwards alone {CAND} {mean(fw[CAND]):.2f} | {OFF} "
             f"{mean(fw[OFF]):.2f}; host load {CAND} {fmt(load[CAND], 0)} | {OFF} {fmt(load[OFF], 0)}; all warm: "
             f"{all(warm[a][s] for a in warm for s in seeds)} -> {'HOLDS' if r6 else 'FAILS'} (at most 0.10 s above off on every seed)")

    T["line"] = "HOLD" if all(T["holds"].values()) else "DO NOT HOLD"
    L.append(f"part 2: the rows {T['line']} ({', '.join(k + (' ok' if v else ' fails') for k, v in T['holds'].items())})")

    # outside the rule: does the hold freeze the start
    L.append("outside the rule: the head's path, frames 1..8 (dx,dy px against frame 0, export; + is down)")
    for a in (CAND, OFF):
        for s in seeds:
            sh = row(a, s)["export"]["r24"]["shift"]
            L.append(f"  {a} seed {s}: " + " ".join(f"{f}:({sh[str(f)][0]:+d},{sh[str(f)][1]:+d})" for f in range(1, 9)))
    T["stale"] = {}
    for a in (CAND, OFF):
        for s in seeds:
            p = subprocess.run([sys.executable, "-I", M1345, "stale", f"{SRC}/{name(a, s)}.yuv"], capture_output=True,
                               text=True)
            T["stale"][f"{a}-s{s}"] = p.stdout.strip()[-600:]
            L.append(f"  stale {a} seed {s}: {p.stdout.strip()[-300:]}")
    json.dump(T, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


main()

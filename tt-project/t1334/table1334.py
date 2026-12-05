#!/usr/bin/env python3
"""table1334.py: the rows of task 1334 as one text table on stdout, read from the files post1334.sh wrote.

Reads /home/smarton/fasth3/private/blur-mystic/{pf-fur,pf-m16,pf-m0,bd,first}/<clip>.txt, rows.jsonl, pairs.jsonl,
bg/rows.jsonl, sound/runs.jsonl, vb/*.log and the job records under /home/smarton/fasth3/data/t1334/out/v1tm025.
The verdict lines are the arithmetic of RULE-MYSTIC-ADD-1.txt (pass line) and RULE-MYSTIC.txt (second view);
the looks (line c of the addition, line 5 of the rule) are not in this file.
"""
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

R = Path("/home/smarton/fasth3/private/blur-mystic")
SRC = Path("/home/smarton/fasth3/data/t1334/out/v1tm025")
OLD = Path("/home/smarton/fasth3/data/t1302/out/v1tm025")
CHAT = Path("/home/smarton/chat-run")
SEEDS = (44, 42, 43)
BOX = "100,330,320,240"
COLS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120)
FUR_LINE = {8: 2.09, 24: 2.15, 120: 2.01}  # RULE-MYSTIC-ADD-1.txt line a
WHOLE_LINE = {8: 1.20, 24: 1.32, 120: 1.22}  # RULE-MYSTIC.txt line 1
ARMS = {
    "C": ("v1tm025-ex4s-10-f8-2p-s%d", "C  start picture, two passes 8+3 (served)"),
    "A": ("v1tm025-ex4s-10-f8r4-2p-s%d", "A  start picture, two passes 8+4"),
    "F": ("v1tm025-ex4fl-10-f4-2p-s%d", "F  first+last, two passes 4+3 (served)"),
    "D": ("v1tm025-ex4s-10-f8-eu-s%d", "D  one pass, 8 Euler forwards (dense)"),
    "K": ("ttc-s%d", "Console LightX2V"),
}
OLD44 = {"D": "v1tm025-ex4s-10-1344x768-f8-eu-s44", "C615": "v1tm025-ex4s-10-1344x768-f8-2p-s44", "E": "v1t-ex4s-10-f8-2p-s44"}


def name(arm, seed, sharp=False):
    n = ARMS[arm][0] % seed
    if arm == "D" and seed == 44 and not (SRC / (n + ".json")).exists():
        n = OLD44["D"]
    return n + (".sharp" if sharp else "")


def pf(folder, clip):
    p = R / folder / (clip + ".txt")
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        m = re.search(r"still\s+(\d+)%\s+flicker\s+([\d.]+)", line)
        if m:
            out["still"], out["flicker"] = int(m.group(1)), float(m.group(2))
        for key in ("detail", "luma"):
            if line.strip().startswith(key):
                v = [float(x) for x in line.split(":", 1)[1].split()]
                out[key] = dict(zip(COLS, v))
    return out if "detail" in out else None


def bands(clip):
    p = R / "bd" / (clip + ".txt")
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        w = line.split()
        if w and w[0] in ("finest", "mid", "coarse"):
            out[w[0]] = {int(w[i][1:]): float(w[i + 1]) for i in range(1, len(w) - 1, 2)}
    return out or None


def first(clip):
    p = R / "first" / (clip + ".txt")
    if not p.exists():
        return None
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", p.read_text())
    return {"text": float(m.group(1)), "leaves": float(m.group(2))} if m else None


def jsonl(p):
    if not Path(p).exists():
        return []
    out = []
    for line in Path(p).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f2(x, w=6, d=2):
    return " " * (w - 1) + "-" if x is None else f"{x:{w}.{d}f}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seeds_of(arm, folder="pf-fur", sharp=False):
    return [s for s in SEEDS if pf(folder, name(arm, s, sharp))]


def detail_block(title, folder, frames, line, arms, sharp_too=True):
    print(f"\n== {title}")
    head = "".join(f"{'f' + str(t):>6}" for t in frames)
    print(f"{'arm':44}{'seed':>5}{head}  flicker still%")
    means = {}
    for arm in arms:
        for sharp in (False, True) if (sharp_too and arm != "K") else (False,):
            rows = []
            for s in SEEDS:
                r = pf(folder, name(arm, s, sharp))
                if not r:
                    continue
                rows.append(r)
                label = ARMS[arm][1] + (" +sharpen" if sharp else "")
                print(f"{label:44}{s:>5}" + "".join(f2(r["detail"].get(t)) for t in frames) + f"  {f2(r.get('flicker'))} {r.get('still', 0):>5}")
            if rows:
                m = {t: mean([r["detail"].get(t) for r in rows]) for t in frames}
                means[(arm, sharp)] = (m, len(rows))
                print(f"{'  mean of ' + str(len(rows)) + (' (sharpened)' if sharp else ''):44}{'':>5}" + "".join(f2(m[t]) for t in frames)
                      + f"  {f2(mean([r.get('flicker') for r in rows]))}")
    if line:
        print(f"{'  pass line':44}{'':>5}" + "".join(f2(line.get(t)) for t in frames))
    return means


def reach(m, line):
    return {t: (m[t] is not None and round(m[t], 2) >= v) for t, v in line.items()}


def words(ok):
    return " ".join(f"f{t} {'reaches' if v else 'MISS'}" for t, v in ok.items())


def main():
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M PST"], capture_output=True, text=True, env={"TZ": "America/Los_Angeles"}).stdout.strip()
    print(f"TABLE of task 1334 (Mystic 0.25 two passes against TT Console LightX2V), written {now}")
    print("clips: 10 s 1344x768 24 fps, hedgehog ex4 inputs, the same start noise per seed in every arm; export x264 veryfast crf 17 mbtree=0")
    print("from lossless frames, raw; '+sharpen' is the same export with -vf unsharp=5:5:0.5:5:5:0 (a measure, never a pass).")
    for t in ("perframe.py", "bands.py", "first.py"):
        print(f"tool {CHAT / t} sha256 {sha(CHAT / t)}")
    print(f"start picture {CHAT / 'chili/ex4-first.jpg'} (cover-cropped to 1344x768 by the tools)")
    print("rule: /home/smarton/fasth3/private/blur-mystic/RULE-MYSTIC.txt (second view) and RULE-MYSTIC-ADD-1.txt (pass line: the fur window)")

    arms = ("K", "C", "A", "F", "D")
    fur = detail_block(f"1. FUR WINDOW (pass line, addition line a): perframe.py detail, BOX={BOX} MARGIN=16, against the start picture's window",
                       "pf-fur", (0, 2, 4, 8, 12, 24, 120), FUR_LINE, arms)
    e = pf("pf-fur", OLD44["E"])
    if e:
        print(f"{'ErosMax 8+3 kept clip of task 1317':44}{44:>5}" + "".join(f2(e["detail"].get(t)) for t in (0, 2, 4, 8, 12, 24, 120)) + f"  {f2(e.get('flicker'))}")
    print("the chat's rows on this window (3 seeds, f8 / f24 / f120): Console 2.39 / 2.45 / 2.31; Mystic 1.21 / 1.36 / 1.96;")
    print("ErosMax two passes 8+3 1.48 / 1.85 / 2.63; ErosMax first+last 4+3 1.48 / 1.90 / 1.90. flicker here is inside the window (not judged).")

    whole = detail_block("2. WHOLE FRAME, 16-pixel border out (second view, RULE-MYSTIC line 1): perframe.py detail, MARGIN=16",
                         "pf-m16", (0, 8, 24, 120), WHOLE_LINE, arms)
    e = pf("pf-m16", OLD44["E"])
    if e:
        print(f"{'ErosMax 8+3 kept clip of task 1317':44}{44:>5}" + "".join(f2(e["detail"].get(t)) for t in (0, 8, 24, 120)) + f"  {f2(e.get('flicker'))}")
    print("the chat's rows (3 seeds, f8 / f24 / f120): Console 1.25 / 1.37 / 1.27; Mystic 1.05 / 1.05 / 0.97; ErosMax 8+3 1.21 / 1.26 / 1.45; ErosMax first+last 4+3 1.12 / 1.20 / 1.24")
    detail_block("3. WHOLE FRAME, no border out: perframe.py detail, MARGIN=0 (the chat's Console row: 1.37 / 1.48 / 1.41)", "pf-m0", (0, 8, 24, 120), None, arms, sharp_too=False)

    print("\n== 4. FINEST BAND (bands.py, MARGIN=16; 1-2 px texture as a share of the start picture's), 3-seed mean")
    for arm in arms:
        rows = [b for b in (bands(name(arm, s)) for s in SEEDS) if b]
        if rows:
            print(f"{ARMS[arm][1]:44} n={len(rows)} " + " ".join(f"{k} " + "/".join(f"{mean([r[k].get(t) for r in rows]):.2f}" for t in (0, 8, 24, 120)) for k in ("finest", "mid", "coarse")))

    print("\n== 5. FLICKER (line 2 / addition d: each figure not above C's by 3% or more), 3-seed mean; raw export")
    print(f"{'arm':44}{'perframe':>9}{'text':>7}{'leaves':>7}   per seed (perframe / text / leaves)")
    flick = {}
    for arm in arms:
        per = []
        for s in SEEDS:
            p, f = pf("pf-m16", name(arm, s)), first(name(arm, s))
            if p and f:
                per.append((s, p["flicker"], f["text"], f["leaves"]))
        if per:
            flick[arm] = tuple(mean([x[i] for x in per]) for i in (1, 2, 3))
            print(f"{ARMS[arm][1]:44}{flick[arm][0]:9.3f}{flick[arm][1]:7.3f}{flick[arm][2]:7.3f}   " + "  ".join(f"s{s} {a:.2f}/{b:.2f}/{c:.2f}" for s, a, b, c in per))
    for arm in ("C", "A", "F"):
        per = [(pf("pf-m16", name(arm, s, True)), first(name(arm, s, True))) for s in SEEDS]
        per = [(p, f) for p, f in per if p and f]
        if per:
            print(f"{ARMS[arm][1] + ' +sharpen':44}{mean([p['flicker'] for p, _ in per]):9.3f}{mean([f['text'] for _, f in per]):7.3f}{mean([f['leaves'] for _, f in per]):7.3f}")

    print("\n== 6. LUMA (line 3: 3-seed mean of perframe.py luma, MARGIN=16, within 2.0 grey levels of C's), frames 0 / 8 / 24 / 120")
    luma = {}
    for arm in arms:
        rows = [p for p in (pf("pf-m16", name(arm, s)) for s in SEEDS) if p and "luma" in p]
        if rows:
            luma[arm] = {t: mean([r["luma"].get(t) for r in rows]) for t in (0, 8, 24, 120)}
            print(f"{ARMS[arm][1]:44}" + "".join(f2(luma[arm][t], 7, 1) for t in (0, 8, 24, 120)))

    rows = {r["name"]: r for r in jsonl(R / "rows.jsonl")}
    print("\n== 7. HEAD ROW (line 4) and POSE at frames 1-2 (addition e): head window (240,328,224,208), whole-pixel match within 24 px")
    print("D = largest drop (px) over frames 1-8 (duck at 3 or more); pose12 = larger head move (px) at frames 1 and 2 (jump at 3 or more)")
    head = {}
    for arm in arms:
        per = [(s, rows[name(arm, s)]["head"]) for s in SEEDS if name(arm, s) in rows]
        if per:
            head[arm] = {"D": {s: h["D"] for s, h in per}, "pose": {s: h["pose12"] for s, h in per}}
            print(f"{ARMS[arm][1]:44} D " + " ".join(f"s{s} {h['D']}" for s, h in per) + f" mean {mean([h['D'] for _, h in per]):.2f}"
                  + " | pose12 " + " ".join(f"s{s} {h['pose12']:.1f}" for s, h in per)
                  + f" | jumps {sum(1 for _, h in per if h['pose12'] >= 3)} of {len(per)}"
                  + " | move f1-f8 " + "; ".join(f"s{s} " + ",".join(f"{m:.0f}" for m in h["move"][1:9]) for s, h in per))

    print("\n== 8. SOUND saved before export (line 6: no run of 3 or more samples at full scale in one channel)")
    sound = {}
    for r in jsonl(R / "sound/runs.jsonl"):
        runs = [c["longest_run"] for c in r.get(">=1.0", [])]
        sound[r["file"].replace(".aud.npy", "")] = max(runs) if runs else 0
    for arm in ("C", "A", "F", "D"):
        per = [(s, sound[name(arm, s)]) for s in SEEDS if name(arm, s) in sound]
        if per:
            print(f"{ARMS[arm][1]:44} longest run at full scale: " + " ".join(f"s{s} {v}" for s, v in per))

    print("\n== 9. SECONDS per clip on the device box (blx04, timed clips after the arm's warm-up clip; the pipeline call, no load)")
    for arm in ("C", "A", "F", "D"):
        recs = []
        for s in SEEDS:
            p = SRC / (ARMS[arm][0] % s + ".json")
            if p.exists():
                recs.append((s, json.loads(p.read_text())))
        if not recs:
            continue
        print(f"{ARMS[arm][1]:44} render_s " + " ".join(f"s{s} {r['render_s']:.2f}" for s, r in recs) + f" | mean {mean([r['render_s'] for _, r in recs]):.2f} s")
        s, r = recs[-1]
        st, sec = r.get("step_s") or [], r.get("sections_s") or {}
        n1 = r.get("lowres_forwards") or 0
        parts = [st[:n1], st[n1:]] if n1 else [st]
        txt = []
        for i, part in enumerate(parts):
            if len(part) >= 2:
                steady = statistics.median(part[1:])
                txt.append(f"{'small' if (n1 and i == 0) else 'full'}: {len(part)} forwards, steady {steady:.3f} s, set-up {part[0] - steady:.3f} s")
        dp = r.get("decode_profile") or {}
        known = sum(v for v in sec.values() if isinstance(v, (int, float)))
        print(f"   s{s}: " + "; ".join(txt) + f"; steps sum {sum(st):.2f} s; sections " + ", ".join(f"{k} {v:.2f}" for k, v in sec.items() if isinstance(v, (int, float)))
              + f"; sections sum {known:.2f} against render_s {r['render_s']:.2f} (residue {r['render_s'] - known:.2f} s)")
        if dp:
            print("   decode: " + ", ".join(f"{k} {v:.3f}" for k, v in dp.items() if isinstance(v, (int, float)))[:200])
        print(f"   refine sigmas {r.get('refine_video_sigmas')} | noise {str(r.get('noise_sha256'))[:60]} | crc32 {r.get('crc32')} | latent {str(r.get('latent_sha256'))[:16]}")
    p615 = OLD / (OLD44["C615"] + ".json")
    c44 = SRC / (ARMS["C"][0] % 44 + ".json")
    if p615.exists() and c44.exists():
        a, b = json.loads(p615.read_text()), json.loads(c44.read_text())
        print(f"   seed 44 served control against job 615's clip (task 1302): crc32 {a.get('crc32')} / {b.get('crc32')}, latent {str(a.get('latent_sha256'))[:16]} / {str(b.get('latent_sha256'))[:16]}"
              f" -> {'the same clip' if a.get('crc32') == b.get('crc32') else 'NOT the same bytes'}")

    pairs = jsonl(R / "pairs.jsonl")
    if pairs:
        print("\n== 10. PSNR / PCC (luma, export against export): A = C against A, F = C against F, Cd / Ad = dense against C / A, C615 = job 615's clip against C")
        print("   " + "  ".join(f"{p['label']} {p['psnr']:.1f} dB {p['pcc']:.3f}" for p in pairs))
        print("   playable pairs (base left, arm right): " + str(R / "pairs"))

    bg = jsonl(R / "bg/rows.jsonl")
    if bg:
        print("\n== 11. BACKGROUND STABILITY (t990/bgstab.py; arm against the dense one-pass clip of the same seed; swim_mean / swim_p95 / warp_err)")
        for r in bg:
            d, a = r.get("dense") or {}, r.get("arm") or {}
            print(f"   {r['label']:34} valid {r.get('valid')} dense {d.get('swim_mean')} / {d.get('swim_p95')} / {d.get('warp_err')}  arm {a.get('swim_mean')} / {a.get('swim_p95')} / {a.get('warp_err')}")
        print("   F is another job kind (a last picture pins its end): its row is not like for like")

    vb = {}
    for p in sorted((R / "vb").glob("*.log")):
        for line in p.read_text().splitlines():
            if line.startswith("VB "):
                try:
                    v = json.loads(line[3:])
                    vb[v.get("tag", p.stem)] = v
                except ValueError:
                    pass
    if vb:
        print("\n== 12. VBENCH (subject_consistency / background_consistency / imaging_quality), raw export")
        for arm in ("D", "C", "A", "F"):
            per = [(s, vb[name(arm, s)]) for s in SEEDS if name(arm, s) in vb]
            if per:
                keys = ("subject_consistency", "background_consistency", "imaging_quality")
                print(f"   {ARMS[arm][1]:44} n={len(per)} mean " + " / ".join(f"{mean([v.get(k) for _, v in per]):.4f}" for k in keys)
                      + " | " + "  ".join(f"s{s} " + "/".join(f"{v.get(k, 0):.3f}" for k in keys) for s, v in per))

    print("\n== VERDICT ARITHMETIC (looks not included: addition line c, rule line 5)")
    for arm in ("C", "A", "F"):
        if (arm, False) not in fur:
            print(f"{ARMS[arm][1]}: no clips yet")
            continue
        m, n = fur[(arm, False)]
        raw = reach(m, FUR_LINE)
        out = [f"{ARMS[arm][1]} (n={n}{'' if n == 3 else ', NOT JUDGED: fewer than three seeds'})"]
        out.append(f"  a fur line raw: {words(raw)} ({'/'.join(f'{m[t]:.2f}' for t in FUR_LINE)} against 2.09/2.15/2.01)")
        if (arm, True) in fur:
            ms = fur[(arm, True)][0]
            sh = reach(ms, FUR_LINE)
            out.append(f"  b with the sharpen: {words(sh)} ({'/'.join(f'{ms[t]:.2f}' for t in FUR_LINE)})"
                       + (" -> reaches the line with the sharpen only = MISS" if all(sh.values()) and not all(raw.values()) else ""))
        if arm in flick and "C" in flick:
            ok = [flick[arm][i] < flick["C"][i] * 1.03 or arm == "C" for i in range(3)]
            out.append("  d flicker against C: " + " ".join(f"{k} {flick[arm][i]:.3f} vs {flick['C'][i]:.3f} {'ok' if ok[i] else 'MISS'}" for i, k in enumerate(("perframe", "text", "leaves"))))
        if arm in head:
            j = [s for s, v in head[arm]["pose"].items() if v >= 3]
            out.append(f"  e pose jump at frames 1-2 (head window, 3 px): seeds {j or 'none'} ({len(j)} of {len(head[arm]['pose'])}); the frames 0-11 sheets are the look")
        if arm in luma and "C" in luma:
            dl = {t: luma[arm][t] - luma["C"][t] for t in (0, 8, 24, 120)}
            out.append("  f luma against C: " + " ".join(f"f{t} {dl[t]:+.1f}" for t in dl) + (" ok" if all(abs(v) <= 2.0 for v in dl.values()) else " MISS"))
        if arm in head and "C" in head:
            duck = [s for s in head[arm]["D"] if head[arm]["D"][s] >= 3 and head["C"]["D"].get(s, 0) < 3]
            md, mc = mean(list(head[arm]["D"].values())), mean(list(head["C"]["D"].values()))
            out.append(f"  f head row: ducks where C does not on seeds {duck or 'none'}; mean D {md:.2f} against C's {mc:.2f} {'ok' if (not duck and md <= mc + 1) else 'MISS'}")
        snd = [sound.get(name(arm, s)) for s in SEEDS]
        if any(v is not None for v in snd):
            out.append(f"  f sound: longest run at full scale per seed {snd} {'ok' if all(v is not None and v < 3 for v in snd) else 'MISS or not read'}")
        if (arm, False) in whole:
            mw = whole[(arm, False)][0]
            out.append(f"  second view (RULE-MYSTIC line 1, whole frame border out): {words(reach(mw, WHOLE_LINE))} ({'/'.join(f'{mw[t]:.2f}' for t in WHOLE_LINE)} against 1.20/1.32/1.22)"
                       + (f"; with the sharpen {'/'.join(f'{whole[(arm, True)][0][t]:.2f}' for t in WHOLE_LINE)}" if (arm, True) in whole else ""))
        print("\n".join(out))


if __name__ == "__main__":
    main()

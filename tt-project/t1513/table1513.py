#!/usr/bin/env python3
"""table1513.py [A_PARTIAL_CLIP]   (task 1513; run with python -I through fasth3-cpu; CPU only; reads clips and rows, renders nothing)

The table of task 1513 from the exported clips of /home/smarton/fasth3/private/mystic-ref/clips and the job records:
  L1  band c of crisp.py v2 (rows/crisp.jsonl), mean of frames 1-106, eyes and quill windows; ratio to the reference
      (seed 44) or to arm O (seeds 42, 43); pass at 0.97 on both windows (RULE-1513.txt).
  L2  flicker of first1420.py (frames 24..last, windows text 1150,300,192 and leaves 0,270,192, each frame's mean step
      removed), here with four decimals: first1420.py prints two, too coarse for a share of a 0.04 difference.
  stage split at seed 44 by the rule's two directions (B full window; A on the frames given, if a partial clip is given).
  seconds a forward at 4 s from the job records (step_s; first step apart).
Writes ROWS-1513.txt and rows/table1513.json there."""
import hashlib
import json, statistics, subprocess, sys
import numpy as np

P = "/home/smarton/fasth3/private/mystic-ref"
D = "/home/smarton/fasth3/data/t1513/out"
ARMS = ["S", "O", "SS", "SA", "SF"]
NAME = {"S": "S as served", "O": "O all three", "SS": "S+SDPA", "SA": "S+AGMM", "SF": "S+FF"}
SEEDS = [44, 42, 43]
WINS = (("text", 1150, 300, 192), ("leaves", 0, 270, 192))


def gray(c):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", c],
                       capture_output=True, text=True)  # fmt: skip
    s = json.loads(r.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def flick(y, lo=24, hi=None):
    """first1420.py's static measure on frames lo..hi (hi exclusive; None = last), unrounded."""
    out = {}
    sx = y.shape[2] / 1344.0
    sy = y.shape[1] / 768.0
    for n, x0, y0, S in WINS:
        a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx)
        win = y[lo:hi, b:b + q, a:a + q]  # fmt: skip
        d = win[1:] - win[:-1]
        d = d - d.mean((1, 2), keepdims=True)
        out[n] = float(np.abs(d).mean())
    return out


def crisp_rows(path):
    rows = {}
    for line in open(path):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows[r["label"]] = r
    return rows


def bandc(r, lo=1, hi=107):
    return {w: float(np.mean(r["win"][w]["c"][lo:hi])) for w in ("eyes", "quill")}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def same(arm):
    """Says whether this task's seed 44 render of the arm exports to the very bytes of task 1437's clip."""
    a, b = sha(f"{P}/clips/dev-{arm}-s44.mp4"), sha(f"{P}/clips/t13-{arm}-s44.mp4")
    return "; this task's render of it exports byte for byte the same file: run to run 0" if a == b else "; this task's render of it differs: run to run"


def verdict(fr, fo, fa, fb):
    """RULE-1513's wording for one window from the four flicker values (ref, O, A, B)."""
    R = fo - fr
    if 100 * R / fr <= 3:
        return "no residue to assign"
    d1, d2 = (fo - fa) / R, (fb - fr) / R
    if abs(d1 - d2) > 0.30:
        return "not separable (interaction): the two directions differ by %.2f" % abs(d1 - d2)
    dec = min(d1, d2) >= 0.30 and min(fo - fa, fb - fr) / fr > 0.03
    den = min(1 - d1, 1 - d2) >= 0.30 and min(fa - fr, fo - fb) / fr > 0.03
    return {(True, True): "both stages carry it", (True, False): "the decode carries it", (False, True): "the denoise carries it",
            (False, False): "neither stage reaches the rule's line"}[(dec, den)]  # fmt: skip


def main():
    apart = sys.argv[1] if len(sys.argv) > 1 else None
    cr = crisp_rows(f"{P}/rows/crisp.jsonl")
    clips = {"ref-s44": f"{P}/clips/ref-s44.mp4", "dev-S-s44": f"{P}/clips/dev-S-s44.mp4", "dev-O-s44": f"{P}/clips/dev-O-s44.mp4",
             "t13-B-s44": f"{P}/clips/t13-B-s44.mp4"}  # fmt: skip
    for a in ARMS:
        for s in SEEDS:
            clips[f"t13-{a}-s{s}"] = f"{P}/clips/t13-{a}-s{s}.mp4"
    Y = {n: gray(c) for n, c in clips.items()}
    F = {n: flick(y) for n, y in Y.items()}
    C = {n: bandc(cr[n]) for n in clips if n in cr}
    out = []
    say = out.append
    say("ROWS-1513 (task 1513). Mystic v1tm025, hedgehog ex4 start picture alone, 4 s = 107 frames, 1344x768, one pass, 8 forwards Euler,")
    say("shift 12/3, raw export. Device clips: blx04 broker, tree f0920c13c067 (jobs O 125, S 136, S+SDPA 140, S+AGMM 144, S+FF 149).")
    say("Reference: authors' code, float32, host CPU of yyz2-d26u02, seed 44 only (task 1437). Rule: RULE-1513.txt.")
    say("")
    say("L1 crispness: band c (1.00 = start picture), mean of frames 1-106. Ratio to the reference (seed 44) or to O (42, 43). Pass = 0.97 at both.")
    say("%-14s %-4s %7s %7s  %7s %7s  %s" % ("arm", "seed", "eyes", "quill", "r.eyes", "r.quill", "L1"))
    res = {"L1": {}, "L2": {}, "flicker": F, "bandc": C}
    for s in SEEDS:
        base = C["ref-s44"] if s == 44 else C[f"t13-O-s{s}"]
        if s == 44:
            say("%-14s %-4d %7.3f %7.3f  %7s %7s" % ("reference", 44, base["eyes"], base["quill"], "1.000", "1.000"))
            c = C["dev-O-s44"]
            say("%-14s %-4d %7.3f %7.3f  %7.3f %7.3f  (1437's O clip%s)" % (
                "O of 1437", 44, c["eyes"], c["quill"], c["eyes"] / base["eyes"], c["quill"] / base["quill"], same("O")))  # fmt: skip
            c = C["dev-S-s44"]
            say("%-14s %-4d %7.3f %7.3f  %7.3f %7.3f  (1437's S clip%s)" % ("S of 1437", 44, c["eyes"], c["quill"], c["eyes"] / base["eyes"], c["quill"] / base["quill"], same("S")))
        for a in ARMS:
            c = C[f"t13-{a}-s{s}"]
            re, rq = c["eyes"] / base["eyes"], c["quill"] / base["quill"]
            ok = re >= 0.97 and rq >= 0.97
            res["L1"][f"{a}-s{s}"] = {"eyes": c["eyes"], "quill": c["quill"], "r_eyes": re, "r_quill": rq, "pass": ok}
            say("%-14s %-4d %7.3f %7.3f  %7.3f %7.3f  %s" % (NAME[a], s, c["eyes"], c["quill"], re, rq, "pass" if ok else "MISS"))
    say("")
    say("Which single setting restores crispness (passes L1 on all three seeds):")
    for a in ("SS", "SA", "SF", "S", "O"):
        rr = [res["L1"][f"{a}-s{s}"] for s in SEEDS]
        say("  %-12s %s   lowest ratio %.3f   %s" % (NAME[a], " ".join("s%d %.3f/%.3f" % (s, r["r_eyes"], r["r_quill"]) for s, r in zip(SEEDS, rr)),
                                                    min(min(r["r_eyes"], r["r_quill"]) for r in rr), "restores" if all(r["pass"] for r in rr) else "does not restore"))  # fmt: skip
    say("")
    say("L2 flicker (grey levels a frame, frames 24-106; four decimals). Over the reference (seed 44) or over O (42, 43; shown only). Miss = more than +3 %.")
    say("%-14s %-4s %8s %8s  %8s %8s" % ("arm", "seed", "text", "leaves", "text %", "leaves %"))
    for s in SEEDS:
        base = F["ref-s44"] if s == 44 else F[f"t13-O-s{s}"]
        rowsn = ([("reference", "ref-s44"), ("O of 1437", "dev-O-s44"), ("S of 1437", "dev-S-s44"), ("B ref latent, our decode", "t13-B-s44")] if s == 44 else []) + [
            (NAME[a], f"t13-{a}-s{s}") for a in ARMS]  # fmt: skip
        for lab, n in rowsn:
            f = F[n]
            pt, pl = 100 * (f["text"] / base["text"] - 1), 100 * (f["leaves"] / base["leaves"] - 1)
            res["L2"][n] = {"text": f["text"], "leaves": f["leaves"], "text_pct": pt, "leaves_pct": pl}
            say("%-14s %-4d %8.4f %8.4f  %+8.1f %+8.1f" % (lab[:24], s, f["text"], f["leaves"], pt, pl))
    say("")
    say("Stage split of the flicker left on O at seed 44 (one seed, one device latent: a reading, not a law).")
    split = {}
    for w in ("text", "leaves"):
        fr, fo, fb = F["ref-s44"][w], F["t13-O-s44"][w], F["t13-B-s44"][w]
        R = fo - fr
        d2 = (fb - fr) / R if R else float("nan")
        split[w] = {"ref": fr, "O": fo, "B": fb, "R": R, "R_pct": 100 * R / fr, "decode_share_dir2": d2, "denoise_share_dir2": 1 - d2,
                    "decode_moves_pct_dir2": 100 * (fb - fr) / fr, "denoise_moves_pct_dir2": 100 * (fo - fb) / fr}  # fmt: skip
        say("  %-6s ref %.4f  O %.4f  residue R %+.4f (%+.1f %% of ref)%s" % (w, fr, fo, R, 100 * R / fr, "  -> no residue to assign (3 % or less)" if 100 * R / fr <= 3 else ""))
        say("         direction 2 (B = our device decode of the reference latent): F(B) %.4f; decode share %.2f (moves %+.1f %% of ref), denoise share %.2f (moves %+.1f %%)" % (
            fb, d2, 100 * (fb - fr) / fr, 1 - d2, 100 * (fo - fb) / fr))  # fmt: skip
    if apart:
        ya = gray(apart)
        n = len(ya)
        say("  direction 1 (A = authors' float32 decode, host CPU of yyz2-d35u08, of the device O latent): %d of 107 frames here; window frames 24-%d only," % (n, n - 1))
        say("  every clip on that same window (a partial reading; the full window cannot be told until the other frames are fetched):")
        if n >= 107:
            out[-2:] = ["  direction 1 (A = authors' float32 decode, host CPU of yyz2-d35u08, of the device O latent): all 107 frames; window frames 24-106:"]
        pa = {}
        for w in ("text", "leaves"):
            fa = flick(ya, 24, n)[w]
            fr, fo, fb = (flick(Y[k], 24, n)[w] for k in ("ref-s44", "t13-O-s44", "t13-B-s44"))
            R = fo - fr
            d1 = (fo - fa) / R if R else float("nan")
            d2 = (fb - fr) / R if R else float("nan")
            pa[w] = {"frames": [24, n - 1], "ref": fr, "O": fo, "A": fa, "B": fb, "R": R, "R_pct": 100 * R / fr, "decode_share_dir1": d1, "denoise_share_dir1": 1 - d1,
                     "decode_share_dir2": d2, "denoise_share_dir2": 1 - d2}  # fmt: skip
            pa[w]["verdict"] = verdict(fr, fo, fa, fb)
            say("  %-6s ref %.4f  O %.4f  A %.4f  B %.4f  R %+.4f (%+.1f %%)  decode share dir 1 %.2f, dir 2 %.2f; denoise share dir 1 %.2f, dir 2 %.2f" % (
                w, fr, fo, fa, fb, R, 100 * R / fr, d1, d2, 1 - d1, 1 - d2))  # fmt: skip
            say("         decode moves %+.1f %% / %+.1f %% of ref (dir 1 / dir 2), denoise moves %+.1f %% / %+.1f %%  ->  on these frames: %s" % (
                100 * (fo - fa) / fr, 100 * (fb - fr) / fr, 100 * (fa - fr) / fr, 100 * (fo - fb) / fr, pa[w]["verdict"]))  # fmt: skip
        split["partial"] = pa
    else:
        say("  direction 1 (A): no clip given: cannot be told here.")
    res["split"] = split
    say("")
    say("Seconds a forward at 4 s (job records' step_s; steady = median of forwards 2-8; first forward apart; a slow outlier forward is named).")
    say("%-14s %-4s %7s %7s %7s  %8s  %s" % ("arm", "seed", "first", "steady", "max", "render_s", "denoise+rest"))
    sec = {}
    for a in ARMS:
        lab = "mysacc" if a == "O" else "mys"
        for s in SEEDS:
            j = json.load(open(f"{D}/{a}/{lab}-ex4-4-E-s{s}.json"))
            st = j["step_s"]
            med = statistics.median(st[1:])
            sec[f"{a}-s{s}"] = {"first": st[0], "steady": med, "max": max(st[1:]), "render_s": j["render_s"], "sections_s": j["sections_s"],
                                "first_clip_of_process": j.get("first_clip_of_process"), "load1": j.get("host", {}).get("load1")}  # fmt: skip
            sc = j["sections_s"]
            say("%-14s %-4d %7.3f %7.3f %7.3f  %8.2f  denoising %.2f + encoder %.2f + vae_encode %.2f + audio %.2f + vae %.2f%s" % (
                NAME[a], s, st[0], med, max(st[1:]), j["render_s"], sc["denoising"], sc["encoder"], sc["vae_encode"], sc["audio"], sc["vae"],
                "  (first clip of the process)" if j.get("first_clip_of_process") else ""))  # fmt: skip
    for a in ARMS:
        sec[a] = statistics.median([sec[f"{a}-s{s}"]["steady"] for s in SEEDS])
    say("steady medians over the three seeds: " + ", ".join("%s %.3f" % (NAME[a], sec[a]) for a in ARMS))
    say("over S: " + ", ".join("%s %+.3f s (%+.0f %%)" % (NAME[a], sec[a] - sec["S"], 100 * (sec[a] / sec["S"] - 1)) for a in ARMS if a != "S"))
    res["seconds_4s"] = sec
    say("")
    say("Shown beside (they decide nothing): background kept (kept_min; 1.00 = the start picture's background is all there) and swim (px a second).")
    say("%-14s %-4s %8s %8s %8s" % ("arm", "seed", "kept_min", "swim", "wobble"))
    bes = {}
    for s in SEEDS:
        for lab, n in ([("reference", "ref-s44"), ("B ref latent, our decode", "t13-B-s44")] if s == 44 else []) + [(NAME[a], f"t13-{a}-s{s}") for a in ARMS]:
            try:
                b, sw = json.load(open(f"{P}/rows/{n}.bg.json")), json.load(open(f"{P}/rows/{n}.swim.json"))
            except (OSError, ValueError):
                say("%-14s %-4d  no row" % (lab[:24], s))
                continue
            bes[n] = {"kept_min": b["kept_min"], "swim_px_s": sw["swim_px_s"], "wobble_px_s": sw["wobble_px_s"]}
            say("%-14s %-4d %8.3f %8.2f %8.2f" % (lab[:24], s, b["kept_min"], sw["swim_px_s"], sw["wobble_px_s"]))
    res["beside"] = bes
    say("")
    say("Cost at 10 s, from task 1430's records only (/home/smarton/fasth3/private/sharp-chili/EUL-STEP.txt, ONE-STEP.txt, NOTE-eul-2.txt; blx04, same tree; no new job):")
    say("  Euler step, the sampler serving runs for Mystic (EUL-SIDE.txt line 2): served 1.807-1.808 s a forward (job 609), SDPA HiFi2 alone 2.163-2.179 (job 610),")
    say("  all three 2.265-2.287 (job 611). All-gather alone and FF-up alone: not on record at 10 s.")
    say("  8 forwards a clip: served 8 x 1.81 = 14.5 s, SDPA alone 8 x 2.17 = 17.4 s (+2.9 s), all three 8 x 2.27 = 18.2 s (+3.7 s).")
    say("  Against 1430's whole-clip render rows: served 16.4-19.9 s, SDPA alone 19.2-19.8 s, all three 20.0-21.3 s; the lowest rows leave 2.0, 1.8 and 1.8 s")
    say("  for the rest of the clip (encode, decode), so the forwards account for the difference.")
    say("  res_multistep rows (not the served picture): served 1.93-1.96, SDPA alone 2.27-2.31, all three 2.40 s a forward.")
    say("  The 4 s clip of this task: +0.082 s a forward for SDPA alone (+14 %); at 10 s +0.36 s (+20 %).")
    say("What 1430's 10 s rows say of SDPA alone (Euler, against the served clip of the same noise): band c above served on 44, 42, 43; against all three")
    say("  its ratio is 1.036/1.105 (s44), 0.972/0.963 (s42), 0.993/1.050 (s43): by this rule's 0.97 line a narrow miss on the quills of seed 42;")
    say("  still-pixel flicker +66 %, +65 %, +24 % over served on 44/42/43; background kept falls on 42 and 43 (0.61 to 0.40, 0.55 to 0.30).")
    open(f"{P}/ROWS-1513.txt", "w").write("\n".join(out) + "\n")
    json.dump(res, open(f"{P}/rows/table1513.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Task #1445: the rows of the HyperFlow Flash clips beside the served 8-step HyperFlow clips of the same request and
seed (task #1429's post folder, read only), the three-seed means of the stream request, the lines of RULE.txt that are
numbers (1-4, 6-8; lines 5 and 9 are read from CRISP-*.txt and the sheets), and the seconds of each clip from its own
record.   rows1445.py [<post dir>]   (standard library only; reads the outputs of post1445.sh)"""
import glob
import json
import re
import statistics
import sys

D = "/home/smarton/fasth3/data/t1445"
R = sys.argv[1] if len(sys.argv) > 1 else D + "/post"
SV = "/home/smarton/fasth3/data/t1429/post"
SERVED = {
    ("ex4s", "e", "44"): "hffe5-ex4s-n243-S-e-s44",
    ("ex4s", "e", "42"): "hffs1-ex4s-n243-S-e-s42",
    ("ex4s", "e", "43"): "hffs1-ex4s-n243-S-e-s43",
    ("ex4s", "a", "44"): "hffs1-ex4s-n243-S-a-s44",
    ("mos", "t", "44"): "hffm1-mos-n243-S-t-s44",
}
COLS = [("text", "text", 3), ("leaves", "leaves", 3), ("pulse", "pulse", 3), ("held", "held%", 0), ("furfl", "furfl", 2), ("fur8", "fur8", 2),
        ("fur24", "fur24", 2), ("fur120", "fur120", 2), ("Y0", "Y0", 1), ("Y8", "Y8", 1), ("Y24", "Y24", 1), ("Y120", "Y120", 1),
        ("max_over_median", "step", 2), ("kept_min", "kept", 3), ("psnr_first_vs_start_picture", "pFirst", 1),
        ("psnr_last_vs_last_picture", "pLast", 1), ("audio_rms", "aRms", 3), ("audio_clipped", "aClip", 0), ("audio_silent_share", "aSil", 2)]


def jload(p):
    try:
        with open(p) as f:
            v = json.load(f)
        return v[0] if isinstance(v, list) and v else v
    except Exception:
        return None


def pulses(post):
    out = {}
    try:
        for line in open(post + "/pulse.jsonl"):
            d = json.loads(line)
            out[d["name"]] = d.get("still", {}).get("amp")
    except Exception:
        pass
    return out


def read(post, n, pulse):
    """the measures of one clip (file stem n, without -raw) from a post folder"""
    r = {"pulse": pulse.get(n)}
    m = jload(f"{post}/method/{n}-raw.json")
    if isinstance(m, dict):
        r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
    try:
        L = open(f"{post}/pf-fur/{n}-raw.txt").read().splitlines()
        fr = [x for x in L if x.strip().startswith("frame")][0].split(":", 1)[1].split()
        de = [x for x in L if x.strip().startswith("detail")][0].split(":", 1)[1].split()
        r["furfl"] = float(re.search(r"flicker ([\d.]+)", L[0]).group(1))
        dd = dict(zip(fr, map(float, de)))
        for f in ("8", "24", "120"):
            r["fur" + f] = dd.get(f)
    except Exception:
        pass
    try:
        c = open(f"{post}/cadence/{n}-raw.txt").read()
        r["held"] = float(re.search(r"held (\d+)%", c).group(1))
    except Exception:
        pass
    b = jload(f"{post}/bgkept/{n}-raw.json")
    if isinstance(b, dict):
        r["kept_min"] = b.get("kept_min")
    try:
        line = [x for x in open(f"{post}/dark/{n}-raw.txt").read().splitlines() if "mean Y" in x][0]
        for f, y in re.findall(r"f(\d+) ([\d.]+)/", line):
            r["Y" + f] = float(y)
    except Exception:
        pass
    s = jload(f"{post}/steps/{n}.json")
    if isinstance(s, dict):
        for k in ("max_over_median", "psnr_first_vs_start_picture", "psnr_last_vs_last_picture", "audio_rms", "audio_clipped", "audio_silent_share"):
            r[k] = s.get(k)
    return r


def fmt(v, nd):
    return "-" if not isinstance(v, (int, float)) else f"{v:.{nd}f}"


def line(label, r):
    return f"{label:<26}" + "".join(f"{fmt(r.get(k), nd):>8}" for k, _, nd in COLS)


def mean(rows):
    out = {}
    for k, _, _ in COLS:
        v = [r.get(k) for r in rows]
        out[k] = sum(v) / len(v) if v and all(isinstance(x, (int, float)) for x in v) else None
    return out


def main():
    pf, ps = pulses(R), pulses(SV)
    clips = {}
    for p in sorted(glob.glob(R + "/clips/flash*-raw.mp4")):
        n = p.rsplit("/", 1)[1][: -len("-raw.mp4")]
        m = re.match(r"^flash([ASO])-(ex4s|mos)-n(\d+)-f(\d)-([eat])-s(\d+)$", n)
        if m:
            clips[n] = m.groups()
    print("HyperFlow Flash rows (task #1445). served = the served 8-step HyperFlow clip of the same request and seed (task #1429).")
    print("text, leaves: still-pixel flicker (method.py); pulse: pulse1432 still.amp; held%: cadence.py; furfl, fur8/24/120: perframe.py head-fur flicker and")
    print("detail against the start picture (TT Console 2.39 / 2.45 / 2.31); Y: mean luma (dark.py); step: largest frame step over")
    print("the median (limit 1.61); kept: bgkept kept_min; pFirst, pLast: luma PSNR of frame 0 / the last frame against the pictures;")
    print("aRms, aClip, aSil: sound level, clipped samples, silent share. '-' = not measured for this request.\n")
    print(f"{'clip':<26}" + "".join(f"{h:>8}" for _, h, _ in COLS))
    data, seen = {}, set()
    for n, (arm, scene, nfr, fw, mode, seed) in sorted(clips.items(), key=lambda kv: (kv[1][1], kv[1][4], kv[1][2], kv[1][5], kv[1][0], kv[1][3])):
        data[n] = read(R, n, pf)
        print(line(f"{arm}{fw} {scene} {mode} s{seed} n{nfr}", data[n]))
        sn = SERVED.get((scene, mode, seed)) if nfr == "243" else None
        if sn and sn not in data:
            data[sn] = read(SV, sn, ps)
        if sn and (sn, arm) not in seen:
            seen.add((sn, arm))
            print(line(f"served8 {scene} {mode} s{seed}", data[sn]))
    # three-seed means of the stream request and the lines of RULE.txt that are numbers
    for arm in "ASO":
        for fw in "468":
            names = [f"flash{arm}-ex4s-n243-f{fw}-e-s{s}" for s in ("44", "42", "43")]
            have = [x for x in names if x in data]
            if not have:
                continue
            seeds = [x.rsplit("-s", 1)[1] for x in have]
            a = mean([data[x] for x in have])
            s = mean([data[SERVED[("ex4s", "e", sd)]] for sd in seeds])
            print(f"\nstream request, {arm}{fw}, seeds {' '.join(seeds)} ({len(have)} of 3):")
            print(line(f"{arm}{fw} mean", a))
            print(line("served8 mean", s))

            def ok(c):
                return "?" if c is None else "holds" if c else "MISS"

            def num(*keys):
                return all(isinstance(a.get(k), (int, float)) and isinstance(s.get(k), (int, float)) for k in keys)

            chk = [
                ("1 flicker (text, leaves <= 1.03 x served)", (a["text"] <= 1.03 * s["text"] and a["leaves"] <= 1.03 * s["leaves"]) if num("text", "leaves") else None),
                ("2 pulse (<= served)", (a["pulse"] <= s["pulse"]) if num("pulse") else None),
                ("3 held frames (<= served)", (a["held"] <= s["held"]) if num("held") else None),
                ("4 fur detail at 8, 24, 120 (not lower by 0.10)", all(a[k] > s[k] - 0.10 for k in ("fur8", "fur24", "fur120")) if num("fur8", "fur24", "fur120") else None),
                ("6 luma at 0, 8, 24, 120 (within 1.0)", all(abs(a[k] - s[k]) <= 1.0 for k in ("Y0", "Y8", "Y24", "Y120")) if num("Y0", "Y8", "Y24", "Y120") else None),
                ("7 last frame and frame 0 (not over 1.0 dB under)", all(a[k] >= s[k] - 1.0 for k in ("psnr_last_vs_last_picture", "psnr_first_vs_start_picture"))
                 if num("psnr_last_vs_last_picture", "psnr_first_vs_start_picture") else None),
                ("8 stream clip: kept not lower by 0.02", (a["kept_min"] >= s["kept_min"] - 0.02) if num("kept_min") else None),
            ]
            for name, c in chk:
                print(f"  line {name}: {ok(c)}")
            print("  lines 5 (thin lines) and 9 (by eye) and the tracking shot of line 8: CRISP-*.txt, BG-*.txt and the sheets")
    sv = data.get(SERVED[("mos", "t", "44")]) or read(SV, SERVED[("mos", "t", "44")], ps)
    for n, g in sorted(clips.items()):
        if g[1] == "mos" and g[2] == "243":
            st, k = data[n].get("max_over_median"), data[n].get("kept_min")
            print(f"\ntracking shot {g[0]}{g[3]} s{g[5]}: line 8 step {fmt(st, 2)} (limit 1.61, served s44 {fmt(sv.get('max_over_median'), 2)}): "
                  f"{'?' if st is None else 'holds' if st < 1.61 else 'MISS'}; kept {fmt(k, 3)} (served s44 {fmt(sv.get('kept_min'), 3)}): "
                  f"{'?' if k is None or sv.get('kept_min') is None else 'holds' if k >= sv['kept_min'] - 0.02 else 'MISS'}; swim: BG-*.txt")
    # seconds, from each clip's own record
    print("\nseconds of each clip (its own record; forward = median gap between denoise events; sections from the pipeline's marks):")
    for n in sorted(clips):
        recs = glob.glob(f"{D}/out/*/{n}.json")
        rec = jload(recs[0]) if recs else None
        if not isinstance(rec, dict):
            continue
        st = rec.get("step_t") or []
        gaps = [b - a for a, b in zip(st, st[1:])]
        fwd = statistics.median(gaps) if gaps else None
        marks = rec.get("marks") or {}
        secs = []
        for k in marks:
            if k.endswith(":start") and k[:-6] + ":end" in marks:
                secs.append((marks[k], k[:-6], marks[k[:-6] + ":end"] - marks[k]))
        secs.sort()
        print(f"{n}: call {fmt(rec.get('call_s'), 2)} s, export {fmt(rec.get('export_s'), 2)} s, forwards {rec.get('forwards')}, forward {fmt(fwd, 3)} s, "
              f"first event at {fmt(st[0] if st else None, 2)}, last at {fmt(st[-1] if st else None, 2)}, first of its kind in the process {rec.get('first_of_kind_in_process')}, job {rec.get('job')}")
        if secs:
            print("   " + "; ".join(f"{name} {dur:.2f} (from {t0:.2f})" for t0, name, dur in secs))
        if gaps:
            print("   gaps between denoise events: " + " ".join(f"{g:.2f}" for g in gaps))


if __name__ == "__main__":
    main()

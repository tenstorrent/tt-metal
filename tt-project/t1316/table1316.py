#!/usr/bin/env python3
"""Task 1316: TABLE-CUTS.txt and the page from the records and the measured rows (RULE-CUTS.txt applied as written).

  table1316.py <result folder> <clip-record folder (holds srv/ and sol/)> [--page]

Reads <result>/rows.jsonl, pairs.jsonl, bg/rows.jsonl, perframe-*.txt and the clip records; prints the table.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

SEEDS = (44, 42)
TARGET = 8.0
BASE = "srv-ex4fl-10-f4-eu-s{s}"
REPEAT = "srv-ex4fl-10-f4-eu-s{s}-b"
# key, cell, clip name, what it is, request keys or change that lands it
ARMS = [
    ("served", "served", BASE, "as served: one pass, 4 full forwards", "-"),
    ("served-repeat", "served-repeat", REPEAT, "as served, second block of the same job", "-"),
    ("2p 4+1", "top-cut-1", "srv-ex4fl-10-f4r1-2p-s{s}", "two passes: 4 small (2/3) + learned upscale + 1 full", "2p"),
    ("2p 3+1", "top-cut-1", "srv-ex4fl-10-f3r1-2p-s{s}", "two passes: 3 small (2/3) + learned upscale + 1 full", "2p"),
    ("2p 4+2", "top-cut-1 (quality arm)", "srv-ex4fl-10-f4r2-2p-s{s}", "two passes: 4 small + 2 full", "2p"),
    ("1p 3", "top-cut-2", "srv-ex4fl-10-f3-eu-s{s}", "one pass, 3 full forwards", "steps"),
    ("ov32", "rank 4 alone", "sol-ex4fl-10-f4-d-s{s}", "decode tile overlap 32, all 4 forwards dense (Sol load)", "ov"),
    ("ov32 + ddds", "top-cut-3", "sol-ex4fl-10-f4-s3-s{s}", "Sol on the last forward, with overlap 32", "sol"),
    ("ov32 + ddss", "top-cut-3", "sol-ex4fl-10-f4-s2-s{s}", "Sol on the last 2 forwards, with overlap 32", "sol"),
    ("ov32 + dsss", "top-cut-3", "sol-ex4fl-10-f4-s1-s{s}", "Sol on the last 3 forwards, with overlap 32", "sol"),
    ("ov32 + 2p 4+1", "best-stack", "sol-ex4fl-10-f4r1-2p-s{s}", "two passes 4 small + 1 full, with overlap 32", "2p"),
    ("ov32 + 2p 3+1", "best-stack", "sol-ex4fl-10-f3r1-2p-s{s}", "two passes 3 small + 1 full, with overlap 32", "2p"),
]
FUR_FRAMES = ("6", "12", "24")
LUMA_FRAMES = ("0", "8", "24", "120")


def jl(path, key):
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[row[key]] = row
    return out


def perframe(folder):
    """perframe.py's rows by clip stem: detail and luma at frames 8, 24, 120, still share and flicker."""
    out = {}
    for path in sorted(Path(folder).glob("perframe-*.txt")):
        cur = None
        for line in path.read_text().splitlines():
            m = re.match(r"(\S+) frames (\d+) still ([\d.]+)% flicker ([\d.]+)", line.strip())
            if m:
                cur = out.setdefault(Path(m.group(1)).name.removesuffix(".mp4"),
                                     {"frames": int(m.group(2)), "still": float(m.group(3)), "flicker": float(m.group(4))})
                continue
            m = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", line)
            if m and cur is not None:
                cur[m.group(1)] = [float(x) for x in m.group(2).split()]
        for row in out.values():
            if "frame" in row and "detail" in row:
                at = {int(f): i for i, f in enumerate(row["frame"])}
                row["d"] = [row["detail"][at[t]] for t in (0, 8, 24, 120) if t in at]
                row["l"] = [row["luma"][at[t]] for t in (0, 8, 24, 120) if t in at]
    return out


def verdict(arm, base, rep, bg):
    """Rows 1-5 of RULE-CUTS.txt for one arm on one seed; returns {row: (pass or None, text)}."""
    def margin(get, floor):
        return max(abs(get(base) - get(rep)), floor(get(base)) if callable(floor) else floor)

    out = {}
    g = lambda r: r["head"]["max_1_8"]
    m = margin(g, 1.0)
    ok = g(arm) <= g(base) + m and (arm["head"]["pulse"] < 3.0 or arm["head"]["pulse"] <= base["head"]["pulse"])
    out["head"] = (ok, f"{g(arm):.1f} px (served {g(base):.1f}, margin {m:.1f}), pulse {arm['head']['pulse']:.1f}")
    ok, parts = True, []
    for k in ("hair", "edge"):
        vals = []
        for t in FUR_FRAMES:
            g = lambda r, t=t, k=k: r["fur"][t][k]
            m = margin(g, lambda v: 0.10 * v)
            good = g(arm) >= g(base) - m
            ok &= good
            vals.append(f"{g(arm):.2f}{'' if good else '!'}")
        parts.append(f"{k} " + "/".join(vals))
    out["fur"] = (ok, ", ".join(parts))
    ok, vals = True, []
    for t in LUMA_FRAMES:
        g = lambda r, t=t: r["luma"][t]
        m = margin(g, 2.0)
        good = abs(g(arm)) <= abs(g(base)) + m
        ok &= good
        vals.append(f"{g(arm):+.1f}{'' if good else '!'}")
    out["luma"] = (ok, "/".join(vals))
    ok, vals = True, []
    for w in ("sign", "leaves"):
        g = lambda r, w=w: r["flicker"][w]
        m = margin(g, lambda v: 0.15 * v)
        good = g(arm) <= g(base) + m
        ok &= good
        vals.append(f"{w} {g(arm):.2f}{'' if good else '!'}")
    out["flicker"] = (ok, ", ".join(vals))
    if bg is None or not bg.get("valid", True) or "arm" not in bg:
        out["background"] = (None, "no row" if bg is None else f"not scored ({bg.get('why', 'not valid')})")
    else:
        d, a = bg["dense"], bg["arm"]
        own = a.get("own", {})
        cams = (d.get("cam_px", 0.0), own.get("cam_px", a.get("cam_px", 0.0)))
        keep = a["static_frac"] / d["static_frac"] if d.get("static_frac") else float("nan")
        text = f"ratio_own {bg['ratio_own']:.2f}, static kept {keep:.2f}, camera {cams[0]:.2f}/{cams[1]:.2f} px"
        if min(cams) < 0.5:
            out["background"] = (None, text + " (still camera: no verdict, row 4 stands)")
        else:
            out["background"] = (not (bg["ratio_own"] > 1.30 or keep < 0.7), text)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def times(rec):
    """Seconds of one clip from the job's timers: the whole, each stage, the forwards and the residue."""
    steps, sec = rec["step_s"], rec["sections_s"]
    return {"clip": rec["render_s"], "text": sec["encoder"], "picture": sec["vae_encode"], "forwards": sum(steps),
            "other": sec["denoising"] - sum(steps), "sound": sec["audio"], "decode": sec["vae"],
            "residue": rec["render_s"] - sum(sec.values()), "steps": steps,
            "join": (rec.get("decode_profile") or {}).get("readback_join"), "load1": rec["host"]["load1"]}


PARTS = ("text", "picture", "forwards", "other", "sound", "decode", "residue")


def main(argv):
    res, recs = Path(argv[0]), Path(argv[1])
    rows = {Path(c).name.removesuffix(".mp4"): r for c, r in jl(res / "rows.jsonl", "clip").items()}
    pairs = jl(res / "pairs.jsonl", "label")
    bgs = jl(res / "bg" / "rows.jsonl", "label")
    pf = perframe(res)
    vb = {}
    for path in sorted((res / "vb").glob("*.log")) if (res / "vb").is_dir() else []:
        for line in path.read_text().splitlines():
            if "VB {" in line:
                vb[path.stem] = json.loads(line[line.index("VB {") + 3:])
    rec = {}
    for label in ("srv", "sol"):
        for path in sorted((recs / label).glob(f"{label}-*.json")):
            rec[path.stem] = json.loads(path.read_text())
    P = print
    have = [a for a in ARMS if all(a[2].format(s=s) in rec for s in SEEDS)]
    t = {a[0]: {s: times(rec[a[2].format(s=s)]) for s in SEEDS} for a in have}
    served = mean([t[k][s]["clip"] for k in ("served", "served-repeat") if k in t for s in SEEDS])

    import hashlib
    import time
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    P("TABLE-CUTS.txt  task 1316 (order o497)  written " + time.strftime("%Y-%m-%d %H:%M PST", time.localtime()))
    P("clip: ErosMax v1t, 10 s (243 frames) 1344x768, first+last frame (hedgehog ex4), seeds 44 and 42, 4 Euler forwards as served;")
    P("tree 1f60777b73a1 (ltx-rt f08d45a1ebf1), blx04 jobs 720 (label srv, serving's load switches) and 722 (label sol: Sol load + decode overlap 32).")
    P("export of every clip here: x264 veryfast crf 17, mbtree=0, no sharpen, from the lossless frames; 'with sharpen' = serving's unsharp 5:5:0.5.")
    P("tools: perframe.py sha256 " + sha("/home/smarton/chat-run/perframe.py")[:16] + " (the fixed one of 02:50 PST 12-05, true units; every number here is from it);")
    P("       RULE-CUTS.txt sha256 " + sha(res / "RULE-CUTS.txt")[:16] + "; measure1316.py sha256 " + sha(Path(__file__).with_name("measure1316.py"))[:16])
    P("host: other tasks kept load1 at 60-99 during both jobs and this task's CPU measure ran beside job 722; the decode's host part did not move with it.")
    P("no person has watched a clip: every verdict below is the rule's.")
    P("")
    P("A. SECONDS PER CLIP (the job's own timers; warm clips, each arm's first clip dropped; a new text encode each clip)")
    P(f"   as served, mean of 2 seeds x 2 blocks: {served:.2f} s; target {TARGET:.1f} s")
    P(f"   {'arm':<15}{'cell':<24}{'s44':>6}{'s42':>7}{'mean':>7}{'saved':>7}{'to 8.0':>8}   " + "".join(f"{x:>9}" for x in PARTS))
    for key, cell, _, what, _ in have:
        m = {x: mean([t[key][s][x] for s in SEEDS]) for x in ("clip",) + PARTS}
        P(f"   {key:<15}{cell:<24}{t[key][44]['clip']:>6.2f}{t[key][42]['clip']:>7.2f}{m['clip']:>7.2f}{served - m['clip']:>+7.2f}"
          f"{m['clip'] - TARGET:>+8.2f}   " + "".join(f"{m[x]:>9.3f}" for x in PARTS))
    P("   parts: text encode, picture encode (two-pass clips encode the pictures at both sizes), forwards = the sum of the")
    P("   per-forward times below, other = the denoise timer minus that sum, sound decode, video decode, residue = the clip")
    P("   minus the five timers (hand-over between stages). parts + residue = the clip by construction; the residue is the row to watch.")
    P("")
    P("   per forward, seconds (seed 44 | seed 42); in a two-pass clip the first full forward carries the learned upscale")
    P("   (about 0.30 s) and the second pass's set-up; the first forward of any clip carries its set-up")
    for key, cell, name, what, _ in have:
        flags = rec[name.format(s=44)].get("dense_flags") or []
        low = rec[name.format(s=44)].get("lowres_forwards") or 0
        kinds = "".join("s" if i < low else ("D" if (name.startswith("srv-") or not flags or flags[i]) else "S")
                        for i in range(len(t[key][44]["steps"])))
        P(f"   {key:<15}{kinds:<8}" + " | ".join(" ".join(f"{x:.2f}" for x in t[key][s]["steps"]) for s in SEEDS) + f"   ({what})")
    P("   kinds: s = small (2/3 size) forward, D = full-size dense forward, S = full-size Sol (sparse attention) forward")
    P("   host while timed: load " + ", ".join(f"{key} {mean([t[key][s]['load1'] for s in SEEDS]):.0f}" for key, *_ in have))
    P("")

    P("B. THE RULE'S ROWS (RULE-CUTS.txt, written before any clip was opened; raw export; each arm against the served clip")
    P("   of the same seed; margin = the larger of served against served-repeat on that seed and the rule's floor; ! = outside)")
    P(f"   {'arm':<15}{'seed':<5}{'verdict':<8}{'head move 1-8':<46}{'fur at 6/12/24 (share of the start picture)':<54}{'luma 0/8/24/120':<26}{'still-pixel flicker':<28}background")
    verdicts = {}
    for key, cell, name, what, _ in have:
        for s in SEEDS:
            n, b, r = name.format(s=s), BASE.format(s=s), REPEAT.format(s=s)
            if not all(x in rows for x in (n, b, r)):
                P(f"   {key:<15}{s:<5}rows not measured yet")
                continue
            if key == "served":
                a = rows[n]
                P(f"   {key:<15}{s:<5}{'base':<8}{a['head']['max_1_8']:.1f} px, pulse {a['head']['pulse']:.1f}".ljust(77)
                  + ("hair " + "/".join(f"{a['fur'][x]['hair']:.2f}" for x in FUR_FRAMES) + ", edge " + "/".join(f"{a['fur'][x]['edge']:.2f}" for x in FUR_FRAMES)).ljust(54)
                  + "/".join(f"{a['luma'][x]:+.1f}" for x in LUMA_FRAMES).ljust(26) + f"sign {a['flicker']['sign']:.2f}, leaves {a['flicker']['leaves']:.2f}")
                continue
            v = verdict(rows[n], rows[b], rows[r], bgs.get(n))
            miss = [x for x, (ok, _) in v.items() if ok is False]
            verdicts.setdefault(key, {})[s] = miss
            word = "repeat" if key == "served-repeat" else ("PASS" if not miss else "MISS")
            P(f"   {key:<15}{s:<5}{word:<8}{v['head'][1]:<46}{v['fur'][1]:<54}{v['luma'][1]:<26}{v['flicker'][1]:<28}{v['background'][1]}")
    P("")
    P("   verdict per cut (passes only when rows 1-5 pass on both seeds):")
    for key, cell, name, what, _ in have:
        if key in ("served", "served-repeat") or key not in verdicts:
            continue
        miss = {s: m for s, m in verdicts[key].items() if m}
        P(f"   {key:<15}{cell:<24}" + ("PASS" if not miss and len(verdicts[key]) == len(SEEDS) else
                                        "MISS: " + "; ".join(f"seed {s}: {', '.join(m)}" for s, m in miss.items()) if miss else "incomplete"))
    P("")

    P("C. BESIDE THE RULE (no pass line): first pass against served, whole-frame detail, the chat's measure, the last frame")
    P(f"   {'arm':<15}{'seed':<5}{'PSNR dB':>8}{'PCC':>7}   {'whole-frame hair share 0/8/24/120':<36}{'perframe detail 0/8/24/120':<28}{'with sharpen':<24}{'pf flicker':>10}{'last PSNR':>10}   VBench subject/background/imaging")
    for key, cell, name, what, _ in have:
        for s in SEEDS:
            n = name.format(s=s)
            if n not in rows:
                continue
            a, pr, f, fs = rows[n], pairs.get(n), pf.get(n, {}), pf.get(n + ".sharp", {})
            v = vb.get(n)
            P(f"   {key:<15}{s:<5}" + (f"{pr['psnr']:>8.2f}{pr['pcc']:>7.3f}" if pr else f"{'-':>8}{'-':>7}") + "   "
              + "/".join(f"{a['whole'][x]['hair']:.2f}" for x in LUMA_FRAMES).ljust(36)
              + "/".join(f"{x:.2f}" for x in f.get("d", [])).ljust(28) + "/".join(f"{x:.2f}" for x in fs.get("d", [])).ljust(24)
              + (f"{f['flicker']:>10.2f}" if f else f"{'-':>10}") + (f"{a['last_psnr']:>10.2f}" if a.get("last_psnr") is not None else f"{'-':>10}")
              + "   " + ("/".join(f"{v[d]:.4f}" for d in ("subject_consistency", "background_consistency", "imaging_quality") if d in v) if v else "-"))
    P("")

    P("D. TT CONSOLE LIGHTX2V AND THE CHAT'S SERVED CLIPS, same measures (clips of /home/smarton/chat-run/cb/b1, read only)")
    P(f"   {'clip':<12}{'luma 0/8/24/120':<26}{'still-pixel flicker':<28}{'whole-frame hair 0/8/24/120':<30}{'perframe detail 0/8/24/120':<28}{'pf flicker':>10}   head move 1-8, fur hair at 12")
    for n in sorted(rows):
        if n.startswith(("ttc-", "sem-", "soe-", "em4-", "oe4-")):
            a, f = rows[n], pf.get(n, {})
            P(f"   {n:<12}" + "/".join(f"{a['luma'][x]:+.1f}" for x in LUMA_FRAMES).ljust(26)
              + f"sign {a['flicker']['sign']:.2f}, leaves {a['flicker']['leaves']:.2f}".ljust(28)
              + "/".join(f"{a['whole'][x]['hair']:.2f}" for x in LUMA_FRAMES).ljust(30)
              + "/".join(f"{x:.2f}" for x in f.get("d", [])).ljust(28) + (f"{f['flicker']:>10.2f}" if f else f"{'-':>10}")
              + f"   {a['head']['max_1_8']:.1f} px, {a['fur']['12']['hair']:.2f}")
    P("")

    P("E. RECONCILE (harness/bin/fasth3-reconcile, tolerance 0.10 s): does the saving in the parts a cut changes explain its clip change?")
    base = {x: mean([t[k][s][x] for k in ("served", "served-repeat") for s in SEEDS]) for x in ("clip",) + PARTS}
    changed = {"2p": ["forwards", "picture"], "steps": ["forwards"], "ov": ["decode"], "sol": ["forwards", "decode"]}
    for key, cell, name, what, kind in have:
        if kind == "-":
            continue
        ch = changed[kind] + (["decode"] if kind == "2p" and name.startswith("sol-") else [])
        for s in SEEDS:
            arm = {x: t[key][s][x] for x in ("clip",) + PARTS}
            got = subprocess.run([str(Path(__file__).resolve().parent.parent / "harness/bin/fasth3-reconcile")], text=True,
                                 input=json.dumps({"base": base, "arm": arm, "changed": ch, "tol": 0.1}), capture_output=True)
            P(f"   {key:<15}seed {s}  {' + '.join(ch):<28}" + (got.stdout.strip() or "reconciles") + ("" if got.returncode in (0, 1) else " [tool error]"))
    if len(argv) > 2:
        page(res, Path(argv[2]), have, rows, verdicts, t, served)
    return 0


def page(res, dst, have, rows, verdicts, t, served):
    """One page: per cut and seed the pair (served left, cut right), its difference video under it, then the fur crops."""
    h = ["<!doctype html><meta charset=utf-8><title>task 1316: stream cuts</title>",
         "<style>body{font:14px sans-serif;max-width:1320px;margin:1em auto}video,img{max-width:100%;display:block;margin:.3em 0}"
         "h2{margin-top:2em}pre{font-size:12px;overflow-x:auto}</style>",
         "<h1>Single-box streaming: per-clip cuts on the 10 s first+last-frame ErosMax clip (task 1316)</h1>",
         f"<p>As served {served:.2f} s on the device, target {TARGET:.1f} s. Each pair: the served clip left, the cut right, same start noise, "
         "raw export (x264 veryfast crf 17, no sharpen). Under each pair its difference video (grey = no difference). "
         "No person has watched these clips: the verdicts are the rule's rows in TABLE-CUTS.txt.</p>",
         '<p><a href="TABLE-CUTS.txt">TABLE-CUTS.txt</a> · <a href="RULE-CUTS.txt">RULE-CUTS.txt</a> · <a href="LIST.txt">LIST.txt</a></p>']
    for key, cell, name, what, kind in have:
        if kind == "-":
            continue
        for s in SEEDS:
            n = name.format(s=s)
            if not (res / "pairs" / f"{n}.mp4").exists():
                continue
            miss = verdicts.get(key, {}).get(s)
            word = "rows not measured" if miss is None else ("rule rows pass on this seed" if not miss else "rule rows missed on this seed: " + ", ".join(miss))
            h.append(f"<h2>{key}, seed {s}: {t[key][s]['clip']:.2f} s ({served - t[key][s]['clip']:+.2f} s saved)</h2><p>{what}. {word}.</p>")
            h.append(f'<video controls loop muted preload=none width=1280 src="pairs/{n}.mp4"></video>')
            h.append(f'<video controls loop muted preload=none width=1280 src="pairs/{n}.diff.mp4"></video>')
    for s in SEEDS:
        for f in sorted(res.glob(f"crops-s{s}*.jpg")):
            h.append(f'<h2>Fur window at frames 6, 12, 24 at 2x, seed {s} ({f.name})</h2><img src="{f.name}">')
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("\n".join(h) + "\n")
    tmp.rename(dst)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

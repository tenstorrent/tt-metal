#!/usr/bin/env python3
"""t1422: the artifact table of the fast stream recipe against the full renders, from post1422.sh's files.

  table1422.py            writes TABLE.txt, table.json and rows-s<seed>.txt (the per-seed ROWS note) under
                          /home/smarton/fasth3/private/fast-vs-full, and prints TABLE.txt

Arms (ErosMax 10 s 1344x768 first+last-frame stream clip, hedgehog ex4, same start noise per seed):
  S one pass 4 as served | F fast 3 small + 1 refine | 5 five full-size Euler steps | 50 v1n, 49 forwards |
  O S with every speed default off | ba bf bs bv one switch off each
Pass lines of RULE.txt (F against 5 and against 50, three-seed means, same raw export): P1 detail not under by more
than 0.10 at each of 8/24/120; P2 fur, sign and leaves flicker each not above by more than 3%; P3 luma offset at
8/24/120 no worse by more than 1.0 grey level; P4 kept_min not under. P5 is the look and is not decided here.
"""
import glob, json, os, re, sys

R = os.environ.get("T1422_R", "/home/smarton/fasth3/private/fast-vs-full")
D = os.environ.get("T1422_D", "/home/smarton/fasth3/data/t1422")
SEEDS = (44, 42, 43)
ARMS = {"S": ("srv", "f4-eu", "one pass 4 as served"), "F": ("srv", "f3r1-2e", "fast 3 small + 1 refine"),
        "5": ("srv", "f5-eu", "5 full-size steps"), "50": ("v1n", "f49-eu", "50 steps (v1n, 49 forwards)"),
        "O": ("off", "f4-eu", "S, every speed default off"),
        "ba": ("ba", "f4-eu", "S, all-gather matmul accurate"), "bf": ("bf", "f4-eu", "S, FF-up HiFi2"),
        "bs": ("bs", "f4-eu", "S, SDPA HiFi2"), "bv": ("bv", "f4-eu", "S, decode tile overlap 64")}
EXPORT = ("export: every clip from its lossless frames with t1345/measure1345.py export --arms raw (x264 veryfast "
          "crf 17 yuv420p bframes=0 mbtree=0, BT.601 tags, 24 fps); no tone hold, no pin, no sharpen, no serving filter")


def name(arm, seed, scene="ex4fl-10"):
    lab, tok, _ = ARMS[arm]
    return f"{lab}-{scene}-{tok}-s{seed}"


def txt(folder, n):
    p = f"{R}/{folder}/{n}.txt"
    return open(p).read() if os.path.exists(p) else ""


def jl(p, key):
    out = {}
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line.startswith("{"):
                r = json.loads(line)
                out[r[key]] = r
    return out


def perframe(t):
    """perframe.py / measure1345 rows text -> {'flicker', 'still', 'detail': {frame: v}, 'luma': {frame: v}}"""
    m = re.search(r"frames (\d+) still (\d+)% flicker ([\d.]+)", t)
    if not m:
        return None
    rows = {k: re.search(rf"^\s*{k}\s*:(.*)$", t, re.M) for k in ("frame", "detail", "luma")}
    if not all(rows.values()):
        return None
    fr = [int(x) for x in rows["frame"].group(1).split()]
    return {"flicker": float(m.group(3)), "still": int(m.group(2)),
            "detail": dict(zip(fr, [float(x) for x in rows["detail"].group(1).split()])),
            "luma": dict(zip(fr, [float(x) for x in rows["luma"].group(1).split()]))}


def dark(t):
    """dark.py text -> luma offset in grey levels against the start picture at 0/8/24/120 (at the mean of frame 0)."""
    a = re.search(r"601 full: Y0 = ([\d.]+)\*pic ([+-][\d.]+).*picture mean 601 ([\d.]+)", t)
    m0 = re.search(r"mean Y / U / V: f0 ([\d.]+)/", t)
    if not (a and m0):
        return None
    a0, b0, pm, y0 = float(a.group(1)), float(a.group(2)), float(a.group(3)), float(m0.group(1))
    off = {0: a0 * pm + b0 - (16 + pm * 219 / 255)}
    for f in (8, 24, 120):
        m = re.search(rf"frame {f}\s+vs frame 0 on still pixels: Y = ([\d.]+)\*Y0 ([+-][\d.]+)", t)
        if m:
            off[f] = off[0] + (float(m.group(1)) - 1) * y0 + float(m.group(2))
    return {k: round(v, 2) for k, v in off.items()}


def clip(n, heads, rows4, extra):
    """every measure of one 10 s hedgehog clip, flat {column: value}; {} when it has no raw export yet"""
    if not os.path.exists(f"{R}/clips/{n}-raw.mp4"):
        return {}
    c = {}
    pf = perframe(txt("pf-fur", n + "-raw"))
    if pf:
        d = pf["detail"]
        c.update(det8=d.get(8), det24=d.get(24), det120=d.get(120), fur_fl=pf["flicker"],
                 share024=round(sum(v for f, v in d.items() if f <= 24) / max(1, sum(f <= 24 for f in d)), 3),
                 furluma8=pf["luma"].get(8), furluma120=pf["luma"].get(120))
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", txt("first", n + "-raw"))
    if m:
        c.update(sign_fl=float(m.group(1)), leaves_fl=float(m.group(2)))
    dk = dark(txt("dark", n + "-raw"))
    if dk:
        c.update({f"luma{f}": v for f, v in dk.items()})
    p = f"{R}/bgkept/{n}-raw.json"
    if os.path.exists(p):
        c["kept_min"] = json.load(open(p)).get("kept_min")
    m = re.search(r"pulse ([\d.]+) held (\d+)% period (\d+)", txt("cadence", n + "-raw"))
    if m:
        c.update(cad_pulse=float(m.group(1)), held=int(m.group(2)), period=int(m.group(3)))
    h = heads.get(n)
    if h and "cannot" not in h:
        c.update(head_D=h.get("D"), head_Dll=h.get("D_lossless"), head_D16=h.get("D16"))
    r = rows4.get(n + "-raw")
    if r:
        c.update(head_18=r["head"]["max_1_8"], pose12=r["head"]["pose12"], last_psnr4=r.get("last_psnr"))
    e = extra.get(n)
    if e:
        c.update(seam_x=e["seams"]["x"]["max"], seam_y=e["seams"]["y"]["max"], join=e["joins"]["max"],
                 join_at=e["joins"]["frame"], join_p8=e["joins"]["p8"], text_pulse=e["text_pulse"],
                 leaves_pulse=e["leaves_pulse"], start_flash=e["start"]["flash"], end_flash=e["end"]["flash"],
                 end_still=e["end"]["still_x"], grain_crawl=e["grain_crawl"])
        if "last" in e:
            c.update(last_luma=e["last"]["luma"], last_det=e["last"]["detail"], last_psnr=e["last"]["psnr"])
        for f in ("24", "120"):
            if f in e.get("colour", {}):
                c[f"dU{f}"], c[f"dV{f}"] = e["colour"][f]
        b = e.get("banding", {}).get("120")
        if b:
            c.update(band_flat=b["flat_share"], band_levels=b["levels"], grain=b["grain"])
        a = e.get("audio")
        if a:
            c.update(lufs=a.get("lufs"), lra=a.get("lra"), clipped=a.get("clipped_share"), peak=a.get("peak"),
                     quiet_db=a.get("quietest_s_dbfs"), hf_share=a.get("share_above_8k"))
    p = f"{D}/out/{n.split('-')[0]}/{n}.json"
    if os.path.exists(p):
        r = json.load(open(p))
        c.update(render_s=r.get("render_s"), denoise_s=(r.get("sections_s") or {}).get("denoising"),
                 decode_s=(r.get("sections_s") or {}).get("vae"), steps=r.get("step_s"), sections=r.get("sections_s"),
                 timed=r.get("timed"), noise=(r.get("noise_sha256") or [{}])[0].get("video"),
                 rendered=(r.get("host") or {}).get("date") if isinstance(r.get("host"), dict) else None)
    return c


def mean(vals):
    v = [x for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return round(sum(v) / len(v), 3) if v else None


def fmt(v, w=7):
    if v is None:
        return "-".rjust(w)
    if isinstance(v, float):
        return (f"{v:.4f}" if abs(v) < 0.01 and v else f"{v:.2f}").rjust(w)
    return str(v).rjust(w)


BLOCKS = [  # title, [(column, heading)]
    ("blur and detail (fur window 100,330,320,240; detail ratio against the start picture; share = mean of the frames read in 0-24)",
     [("det8", "det8"), ("det24", "det24"), ("det120", "det120"), ("share024", "share")]),
    ("shimmer and flicker on still pixels (fur window; sign text 1150,300,192; leaves 0,270,192)",
     [("fur_fl", "fur"), ("sign_fl", "sign"), ("leaves_fl", "leaves"), ("text_pulse", "sgnpuls"), ("leaves_pulse", "lvpuls"),
      ("grain_crawl", "crawl")]),
    ("darkening after the first frame (luma offset against the start picture, grey levels) and colour shift (U, V)",
     [("luma0", "luma0"), ("luma8", "luma8"), ("luma24", "luma24"), ("luma120", "lum120"), ("dU24", "dU24"), ("dV24", "dV24"),
      ("dU120", "dU120"), ("dV120", "dV120")]),
    ("head dip in frames 1-8 (D px on the export | on lossless frames; 3 or more = ducks), pose jump, held frames, pulse",
     [("head_D", "D"), ("head_Dll", "Dlossl"), ("head_D16", "D16"), ("head_18", "max1-8"), ("pose12", "pose12"),
      ("held", "held%"), ("cad_pulse", "pulse"), ("period", "period")]),
    ("background kept, decode joins in space (seam: step across a line / its neighbours, as a ratio to the picture) and time",
     [("kept_min", "keptmin"), ("seam_x", "seam_x"), ("seam_y", "seam_y"), ("join", "join"), ("join_at", "at"),
      ("join_p8", "per8")]),
    ("first and last frames (flash = mean-luma step / body median; last frame against the last picture)",
     [("start_flash", "st.flsh"), ("end_flash", "endflsh"), ("end_still", "endstil"), ("last_luma", "lastlum"),
      ("last_det", "lastdet"), ("last_psnr", "lastdB")]),
    ("banding and grain on the smoothest still window at frame 120; audio by its own quality",
     [("band_flat", "flat"), ("band_levels", "levels"), ("grain", "grain"), ("lufs", "LUFS"), ("lra", "LRA"),
      ("clipped", "clipped"), ("quiet_db", "quietdB"), ("hf_share", ">8kHz")]),
    ("seconds per clip on the device (job log: whole render, denoise, decode)",
     [("render_s", "clip_s"), ("denoise_s", "denoise"), ("decode_s", "decode")]),
]
P1, P2, P3 = ("det8", "det24", "det120"), ("fur_fl", "sign_fl", "leaves_fl"), ("luma8", "luma24", "luma120")


def passes(f, ref):
    """the four measured pass lines of F against one reference arm's values -> {line: (ok, text)}"""
    out = {}
    if not f or not ref:
        return out
    if all(f.get(k) is not None and ref.get(k) is not None for k in P1):
        gaps = [round(f[k] - ref[k], 2) for k in P1]
        out["P1 detail"] = (min(gaps) >= -0.10, "F less ref at 8/24/120 " + "/".join(f"{g:+.2f}" for g in gaps))
    if all(f.get(k) is not None and ref.get(k) for k in P2):
        pc = [round(100 * (f[k] / ref[k] - 1), 1) for k in P2]
        out["P2 flicker"] = (max(pc) <= 3.0, "F against ref, fur/sign/leaves " + "/".join(f"{p:+.1f}%" for p in pc))
    if all(f.get(k) is not None and ref.get(k) is not None for k in P3):
        w = [round(abs(f[k]) - abs(ref[k]), 2) for k in P3]
        out["P3 luma"] = (max(w) <= 1.0, "|F| less |ref| at 8/24/120 " + "/".join(f"{x:+.2f}" for x in w))
    if f.get("kept_min") is not None and ref.get("kept_min") is not None:
        out["P4 background"] = (f["kept_min"] >= ref["kept_min"], f"kept_min F {f['kept_min']:.3f} ref {ref['kept_min']:.3f}")
    return out


def main():
    heads = json.load(open(f"{R}/headdrop.json")) if os.path.exists(f"{R}/headdrop.json") else {}
    rows4, extra = jl(f"{R}/rows.jsonl", "name"), jl(f"{R}/extra.jsonl", "clip")
    pairs, aud = jl(f"{R}/pairs.jsonl", "label"), jl(f"{R}/audcos.jsonl", "label")
    T = {a: {s: clip(name(a, s), heads, rows4, extra) for s in SEEDS} for a in ARMS}
    arms = [a for a in ARMS if any(T[a][s] for s in SEEDS)]
    cols = sorted({k for a in arms for s in SEEDS for k, v in T[a][s].items() if isinstance(v, (int, float))})
    M = {a: {k: mean([T[a][s].get(k) for s in SEEDS]) for k in cols} for a in arms}
    L = ["ErosMax 10 s first+last-frame stream clip, hedgehog ex4, 1344x768, rendered on blx04, ltx-rt 74d30a3909cd",
         EXPORT, "arms: " + "; ".join(f"{a} = {ARMS[a][2]}" for a in arms), ""]
    for scope in ["mean"] + list(SEEDS):
        have = [a for a in arms if scope == "mean" or T[a][scope]]
        if not have:
            continue
        n = {a: sum(bool(T[a][s]) for s in SEEDS) for a in have}
        L.append(f"=== {'three-seed means (seeds read per arm: ' + ', '.join(f'{a} {n[a]}' for a in have) + ')' if scope == 'mean' else 'seed ' + str(scope)}")
        for title, cs in BLOCKS:
            L.append(title)
            L.append("  arm " + "".join(h.rjust(8) for _, h in cs))
            for a in have:
                v = M[a] if scope == "mean" else T[a][scope]
                L.append(f"  {a:<4}" + "".join(fmt(v.get(k), 8) for k, _ in cs))
        L.append("")
    # pass lines
    res = {"means": M, "seeds": {a: {str(s): T[a][s] for s in SEEDS} for a in arms}, "pass": {}}
    L.append("=== pass lines of RULE.txt, F against each full arm (P5, the look, is decided on the crops and diff videos)")
    for ref in ("5", "50"):
        for scope in ["mean"] + list(SEEDS):
            if scope == "mean":
                both = [s for s in SEEDS if T["F"][s] and T.get(ref, {}).get(s)]
                f = {k: mean([T["F"][s].get(k) for s in both]) for k in cols}
                r = {k: mean([T[ref][s].get(k) for s in both]) for k in cols}
                tag = f"mean of seeds {','.join(map(str, both)) or 'none'}"
            else:
                f, r, tag = T["F"][scope], T.get(ref, {}).get(scope, {}), f"seed {scope}"
            p = passes(f, r)
            if p:
                res["pass"][f"F-vs-{ref} {tag}"] = {k: [bool(ok), t] for k, (ok, t) in p.items()}
                L.append(f"  F against {ref}, {tag}: " + "; ".join(f"{k} {'holds' if ok else 'MISSES'} ({t})" for k, (ok, t) in p.items()))
    # the all-off arm and the bisect line
    L += ["", "=== speed defaults: O (and one switch at a time) against S, same noise"]
    for s in SEEDS:
        S, O = T["S"][s], T["O"][s]
        if S and O and S.get("det8") is not None and O.get("det8") is not None:
            g = [round(O[k] - S[k], 2) for k in P1]
            fl = round(100 * (O["fur_fl"] / S["fur_fl"] - 1), 1)
            trig = max(g) >= 0.10 or fl <= -3.0
            L.append(f"  seed {s}: O less S fur detail at 8/24/120 {'/'.join(f'{x:+.2f}' for x in g)}, fur flicker {fl:+.1f}%, "
                     f"clip {O.get('render_s')} s against {S.get('render_s')} s: bisect {'TRIGGERS' if trig else 'does not trigger'}")
            res.setdefault("bisect", {})[str(s)] = {"gain": g, "flicker_pct": fl, "triggers": trig}
    # the rule's trigger is on the three-seed means; then one switch at a time against S (RULE.txt step 4): a switch
    # is named when turning it off alone gains at least half of O's gain (on the same seeds)
    ok = lambda a, s: bool(T.get(a, {}).get(s)) and all(T[a][s].get(k) is not None for k in P1 + P2)
    both = [s for s in SEEDS if ok("S", s) and ok("O", s)]

    def less(a, seeds):  # arm a less S over these seeds: detail gains, flicker % (fur, sign, leaves), seconds a clip
        A = {k: mean([T[a][s].get(k) for s in seeds]) for k in cols}
        S = {k: mean([T["S"][s].get(k) for s in seeds]) for k in cols}
        warm = [s for s in seeds if s != SEEDS[0]] or seeds  # a job's first clip (seed 44) carries the warm-up
        sec = f"warm seconds (seeds {','.join(map(str, warm))}) " + ", ".join(
            f"{h} {fmt(mean([T[a][s].get(k) for s in warm]), 1).strip()} against {fmt(mean([T['S'][s].get(k) for s in warm]), 1).strip()}"
            for k, h in (("render_s", "clip"), ("denoise_s", "denoise"), ("decode_s", "decode")))
        return [round(A[k] - S[k], 3) for k in P1], [round(100 * (A[k] / S[k] - 1), 1) for k in P2], sec

    if both:
        g, fl, sec = less("O", both)
        trig = max(g) >= 0.10 or fl[0] <= -3.0
        L.append(f"  mean of seeds {','.join(map(str, both))}: O less S fur detail at 8/24/120 {'/'.join(f'{x:+.3f}' for x in g)}, "
                 f"flicker fur/sign/leaves {'/'.join(f'{x:+.1f}%' for x in fl)}, {sec}: bisect {'TRIGGERS' if trig else 'does not trigger'}")
        res.setdefault("bisect", {})["mean"] = {"seeds": both, "gain": g, "flicker_pct": fl, "triggers": trig}
        for b in ("ba", "bf", "bs", "bv"):
            sb = [s for s in both if ok(b, s)]
            if not sb:
                continue
            gb, flb, secb = less(b, sb)
            go, flo, _ = less("O", sb)
            i = max(range(len(P1)), key=lambda j: go[j])
            sh = {"detail": round(gb[i] / go[i], 2) if go[i] > 0 else None,
                  **{k: (round(flb[j] / flo[j], 2) if flo[j] < 0 else None) for j, k in enumerate(P2)}}
            named = (go[i] > 0 and gb[i] >= 0.5 * go[i]) or (flo[0] <= -3.0 and flb[0] <= 0.5 * flo[0])
            L.append(f"  {b} ({ARMS[b][2]}) less S, seeds {','.join(map(str, sb))}: fur detail {'/'.join(f'{x:+.3f}' for x in gb)}, "
                     f"flicker fur/sign/leaves {'/'.join(f'{x:+.1f}%' for x in flb)}, {secb}; share of O's gain: detail at frame "
                     f"{P1[i][3:]} {sh['detail']}, flicker fur {sh['fur_fl']} sign {sh['sign_fl']} leaves {sh['leaves_fl']}: "
                     f"{'NAMED by the rule (at least half of the gain)' if named else 'not named'}")
            res.setdefault("one_switch", {})[b] = {"seeds": sb, "gain": gb, "flicker_pct": flb, "share": sh, "named": named}
    # first pass: PSNR, PCC, audio cosine of the same-noise pairs
    if pairs:
        L += ["", "=== same-noise pairs, first pass (PSNR dB, PCC over the raw exports; audio cosine of the two waves)"]
        for lab, p in pairs.items():
            L.append(f"  {lab:<18} PSNR {p['psnr']:.2f}  PCC {p['pcc']:.4f}" + (f"  audio cos {aud[lab]['cosine']:.4f}" if lab in aud else ""))
    # cross-check with the relayer's front-door clips (method.py on both sides)
    L += ["", "=== cross-check with the relayer's front-door clips of tonight (cb/b4: sf = fast 3+1, so = one pass), method.py",
          "  clip                                       text leaves  still   f8   f24  f120"]
    for s in SEEDS:
        for lab, n in ((f"cb/b4 so s{s} (front door)", f"cb-b4-so-s{s}"), (f"S s{s} serving-like export", name("S", s) + "-srvx"),
                       (f"S s{s} raw export", name("S", s) + "-raw"), (f"cb/b4 sf s{s} (front door)", f"cb-b4-sf-s{s}"),
                       (f"F s{s} serving-like export", name("F", s) + "-srvx"), (f"F s{s} raw export", name("F", s) + "-raw")):
            p = f"{R}/method/{n}.json"
            if os.path.exists(p):
                m = json.load(open(p))[0]
                sh = m.get("sharp", {})
                res.setdefault("cross", {})[lab] = {"text": m.get("static_text"), "leaves": m.get("static_leaves"),
                                                    "still": m.get("static_still"), "f8": sh.get("8"), "f24": sh.get("24"), "f120": sh.get("120")}
                L.append(f"  {lab:<40}" + "".join(fmt(x, 7) for x in (m.get("static_text"), m.get("static_leaves"), m.get("static_still"),
                                                                        sh.get("8"), sh.get("24"), sh.get("120"))))
    # the 4 s start-picture clips (msg 3556)
    four = sorted(glob.glob(f"{D}/out/srv/srv-ex4s-4-*.json"))
    if four:
        L += ["", "=== 4 s start-picture clips as served (97 frames, 1344x768, web two-pass 8 small + 3 full LCM): fur detail at 8/24/96"]
        for p in four:
            n = os.path.basename(p)[:-5]
            r = json.load(open(p))
            pf = perframe(txt("pf-fur", n + "-raw"))
            ns = "; ".join(f"{d.get('draw')} video {d.get('video')}" for d in (r.get("noise_sha256") or []))
            if pf:
                d = pf["detail"]
                res.setdefault("four", {})[n] = {"det": [d.get(8), d.get(24), d.get(96)], "flicker": pf["flicker"], "noise": r.get("noise_sha256"),
                                                 "render_s": r.get("render_s")}
                L.append(f"  {n}: detail {d.get(8)} / {d.get(24)} / {d.get(96)}, fur flicker {pf['flicker']}, clip {r.get('render_s')} s")
            L.append(f"    start noise sha256: {ns}")
    # the face scene
    faces = sorted(glob.glob(f"{R}/pf-face/*-face.txt"))
    if faces:
        L += ["", "=== faces and hands (scene ex6, seed 44, orbiting camera): detail ratio of the face window 270,100,240,220 and the hands window 340,480,220,140 against its start picture at 8/24/120"]
        for p in faces:
            n = os.path.basename(p)[:-9]
            row = []
            for w in ("face", "hands"):
                pf = perframe(txt("pf-face", f"{n}-{w}"))
                if pf:
                    d = pf["detail"]
                    row.append(f"{w} {d.get(8)} / {d.get(24)} / {d.get(120)}")
            b = f"{R}/bgkept/{n}-raw.json"
            L.append(f"  {n}: " + "; ".join(row) + (f"; kept_min {json.load(open(b)).get('kept_min')}" if os.path.exists(b) else ""))
        for lab, r in jl(f"{R}/bgstab.jsonl", "label").items():
            L.append(f"  background stability {lab}: " + json.dumps({k: r[k] for k in r if k not in ('label', 'dense', 'arm')})[:300])
    # VBench (score1422.sh: fasth3-score on the raw exports), last "VB {json}" line of each log
    def vbline(path):
        out = {}
        if os.path.exists(path):
            for ln in open(path, errors="replace"):
                if ln.startswith("VB "):
                    try:
                        out = json.loads(ln[3:])
                    except ValueError:
                        pass
        return out
    VBD = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")
    vb = {}
    for a in arms:
        for s in SEEDS:
            n = name(a, s)
            d = {}
            d.update(vbline(f"{R}/vb/{n}.fast.log")); d.update(vbline(f"{R}/vb/{n}.ms.log"))
            d = {k: d[k] for k in VBD if isinstance(d.get(k), (int, float))}
            if d:
                vb.setdefault(a, {})[s] = d
    if vb:
        L += ["", "=== VBench on the raw exports (fasth3-score; higher is better; mean over the seeds scored)",
              "  arm  seeds " + " ".join(f"{k[:14]:>14}" for k in VBD)]
        for a in vb:
            for s in list(vb[a]) + ["mean"]:
                if s == "mean":
                    vals = {k: [vb[a][x][k] for x in vb[a] if k in vb[a][x]] for k in VBD}
                    row = {k: round(sum(v) / len(v), 4) for k, v in vals.items() if v}
                else:
                    row = vb[a][s]
                L.append(f"  {a:<4} {('s' + str(s)) if s != 'mean' else 'mean':<5} " + " ".join(
                    f"{row[k]:>14.4f}" if isinstance(row.get(k), (int, float)) else f"{'-':>14}" for k in VBD))
        res["vbench"] = {a: {str(s): v for s, v in vb[a].items()} for a in vb}
    open(f"{R}/TABLE.txt", "w").write("\n".join(L) + "\n")
    json.dump(res, open(f"{R}/table.json", "w"), indent=1)
    # the per-seed ROWS note text
    for s in SEEDS:
        if not (T["F"][s] and T["S"][s]):
            continue
        o = [f"ROWS fast-vs-full erosmax s{s} (10 s 1344x768 first+last-frame stream clip, hedgehog, same start noise, blx04, ltx-rt 74d30a3909cd, raw export)"]
        for a in arms:
            v = T[a][s]
            if not v:
                continue
            o.append(f"{a}: detail {fmt(v.get('det8'), 1)}/{fmt(v.get('det24'), 1)}/{fmt(v.get('det120'), 1)} flicker fur {fmt(v.get('fur_fl'), 1)} sign {fmt(v.get('sign_fl'), 1)} "
                     f"leaves {fmt(v.get('leaves_fl'), 1)} luma {fmt(v.get('luma8'), 1)}/{fmt(v.get('luma24'), 1)}/{fmt(v.get('luma120'), 1)} kept {fmt(v.get('kept_min'), 1)} "
                     f"head D {v.get('head_D')} last {fmt(v.get('last_luma'), 1)} {v.get('render_s')} s")
        for ref in ("5", "50"):
            p = passes(T["F"][s], T.get(ref, {}).get(s, {}))
            if p:
                o.append(f"F against {ref}: " + "; ".join(f"{k} {'holds' if ok else 'MISSES'} ({t})" for k, (ok, t) in p.items()))
        o.append("columns: fur detail at 8/24/120 (ratio to the start picture), flicker on still pixels, luma offset at 8/24/120 (grey levels), kept_min, head dip px, last-frame luma, seconds per clip")
        o.append("clips and diff videos: " + " ".join(f"{R}/clips/{name(a, s)}-raw.mp4 {R}/clips/{name(a, s)}-diff.mp4" for a in arms if T[a][s]))
        open(f"{R}/rows-s{s}.txt", "w").write("\n".join(o) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

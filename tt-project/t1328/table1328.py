#!/usr/bin/env python3
"""Task 1328: TABLE-SHARP2P.txt from the files post1328.sh and post1328x.sh wrote, by the lines of RULE-SHARP2P.txt
(its first lines (i)-(iii) and the dated lines D1-D4 of 06:05 PST 12-05).

  table1328.py <result folder> [--short]

Reads tools/perframe.<tag>.m{0,16}.txt, tools/bands.<tag>.m{0,16}.txt, tools/first.<tag>.txt, rows.jsonl,
bg/rows.jsonl, pairs.jsonl and vb/*.log. A file that is not there yet gives 'pending', never a guess.
Every detail row leads with MARGIN=16 (a 16-pixel border left out); the whole frame (MARGIN=0) stands beside it.
--short prints the deciding rows only (for the ROWS note)."""
import json
import re
import sys
from pathlib import Path

MODES = ["st.sharp", "st", "me.sharp", "me"]
WHAT = {"st.sharp": "serving's stream encode, sharpened (DECIDES)", "st": "serving's stream encode, plain",
        "me.sharp": "measure export, sharpened", "me": "measure export, plain"}
FR = [8, 24, 120]
FR0 = [0, 8, 24, 120]
LINE = {8: 1.20, 24: 1.32, 120: 1.22}  # D1: Console's row with the border left out, less 0.05
CONSOLE_SAID = {16: {8: 1.25, 24: 1.37, 120: 1.27}, 0: {8: 1.37, 24: 1.48, 120: 1.41}}  # the update of 05:40 PST
SETS = [
    {"key": "lcm", "tag": "", "base": "SRV", "seeds": ["44", "42"],
     "arms": {"2P": "3 small + 1 full (LCM step)", "O32": "3 small + 1 full, overlap 32 (LCM step)"},
     "title": "LCM SET: task 1316's lossless frames; served = one pass 4 Euler, the two-pass arms were rendered with "
              "the LCM step"},
    {"key": "eu", "tag": "eu.", "base": "SRVe", "seeds": ["44", "42"],
     "arms": {"2Pe": "3 small + 1 full (Euler step)"},
     "title": "EULER SET (D3): task 1324's dumps of blx04 job 738; both arms Euler, the sampler its 10-seed head row "
              "is rendered with"},
]


def perframe(path):
    out, name, cols = {}, None, None
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line and not line[0].isspace() and " frames " in line:
            name = line.split()[0].removesuffix(".mp4")
            m = re.search(r"still (\d+)% flicker ([\d.]+)", line)
            out[name] = {"still": int(m.group(1)), "flicker": float(m.group(2))}
        elif line.strip().startswith("frame"):
            cols = [int(x) for x in line.split(":", 1)[1].split()]
        elif line.strip().startswith("detail"):
            out[name]["detail"] = dict(zip(cols, [float(x) for x in line.split(":", 1)[1].split()]))
        elif line.strip().startswith("luma"):
            out[name]["luma"] = dict(zip(cols, [float(x) for x in line.split(":", 1)[1].split()]))
    return out


def bands(path):
    out, name = {}, None
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line and not line[0].isspace():
            name = line.strip().removesuffix(".mp4")
            out[name] = {}
        elif name:
            t = line.split()
            out[name][t[0]] = {int(t[i][1:]): float(t[i + 1]) for i in range(1, len(t) - 1, 2)}
    return out


def first(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.search(r"static text (\S+) leaves (\S+)", line)
        if m:
            out[line.split()[0].removesuffix(".mp4")] = {"sign": float(m.group(1)), "leaves": float(m.group(2))}
    return out


def jsonl(path, key):
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r[key]] = r
    return out


def vb(folder):
    out = {}
    for p in sorted(folder.glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                r = json.loads(line[3:])
                out[r["tag"]] = r
    return out


def f2(v):
    return "  -  " if v is None else f"{v:5.2f}"


def trio(d, frames=FR):
    return " / ".join("-" if d is None or t not in d else f"{d[t]:.2f}" for t in frames)


def under_line(detail):
    return [t for t in FR if round(detail[t], 2) < LINE[t]]


def bg_text(r, lead="background"):
    """(text, verdict) of one bgstab row by RULE-CUTS row 5: verdict None = still camera or not scored"""
    if r is None:
        return f"{lead}: pending", "pending"
    if not r.get("valid", True) or "arm" not in r:
        return f"{lead}: not scored ({r.get('why', 'not valid')})", None
    d, x = r["dense"], r["arm"]
    cams = (d.get("cam_px", 0.0), x.get("own", {}).get("cam_px", x.get("cam_px", 0.0)))
    keep = x["static_frac"] / d["static_frac"] if d.get("static_frac") else float("nan")
    text = (f"{lead}: ratio_own {r['ratio_own']:.2f}, static kept {keep:.2f}, "
            f"camera {cams[0]:.2f} / {cams[1]:.2f} px a frame")
    if min(cams) < 0.5:
        return text + "  still camera: no verdict", None
    swims = r["ratio_own"] > 1.30 or keep < 0.7
    return text + ("  MISS (swims)" if swims else "  ok"), ("MISS" if swims else "ok")


def decide(R, S):
    """lines (i)-(iv) of the rule on st.sharp, per arm and seed of one set"""
    mode = "st.sharp"
    pf = {mg: perframe(R / "tools" / f"perframe.{S['tag']}{mode}.m{mg}.txt") for mg in (16, 0)}
    fp = first(R / "tools" / f"first.{S['tag']}{mode}.txt")
    rows = jsonl(R / "rows.jsonl", "name")
    bg = jsonl(R / "bg" / "rows.jsonl", "label")
    res = {}
    for arm in S["arms"]:
        for s in S["seeds"]:
            a, b = f"{arm}-s{s}.{mode}", f"{S['base']}-s{s}.{mode}"
            cell = {"lines": [], "miss": [], "pending": []}
            # (i) detail against served, both readings
            for mg in (16, 0):
                if a not in pf[mg] or b not in pf[mg]:
                    cell["pending"].append(f"(i) margin {mg}")
                    continue
                da, db = pf[mg][a]["detail"], pf[mg][b]["detail"]
                bad = [t for t in FR if round(da[t], 2) < round(db[t], 2)]
                cell["lines"].append(f"(i) detail 8/24/120, {'MARGIN=16  ' if mg else 'whole frame'}: arm {trio(da)}  "
                                     f"served {trio(db)}  " + ("ok" if not bad else "MISS at frame " + ", ".join(map(str, bad))))
                cell["miss"] += [f"(i) detail frame {t} margin {mg}: {da[t]:.2f} against {db[t]:.2f}" for t in bad]
            # (iv) the line, MARGIN=16
            if a in pf[16]:
                da = pf[16][a]["detail"]
                bad = under_line(da)
                cell["lines"].append(f"(iv) the line 1.20 / 1.32 / 1.22, MARGIN=16: arm {trio(da)}  "
                                     + ("ok" if not bad else "MISS at frame " + ", ".join(map(str, bad)))
                                     + (f"   (served {trio(pf[16][b]['detail'])}: "
                                        + ("on the line" if not under_line(pf[16][b]["detail"]) else
                                           "under at " + ", ".join(map(str, under_line(pf[16][b]["detail"])))) + ")"
                                        if b in pf[16] else ""))
                cell["miss"] += [f"(iv) detail frame {t} margin 16: {da[t]:.2f} under {LINE[t]:.2f}" for t in bad]
            else:
                cell["pending"].append("(iv) the line")
            # (ii) flicker
            if a in rows and b in rows and a in fp and b in fp:
                for w in ("sign", "leaves"):
                    x3, y3 = rows[a]["flicker"][w], rows[b]["flicker"][w]
                    x2, y2 = fp[a][w], fp[b][w]
                    up3, up2 = x3 > 1.03 * y3 + 1e-9, x2 > 1.03 * y2 + 1e-9
                    word = "ok" if not (up3 or up2) else ("MISS" if up3 and up2 else "split = MISS")
                    cell["lines"].append(f"(ii) flicker {w:<6}: arm {x3:.3f}  served {y3:.3f}  ratio {x3 / y3:.2f}"
                                         f"   first.py {x2:.2f} / {y2:.2f}  {word}")
                    if up3 or up2:
                        cell["miss"].append(f"(ii) flicker {w}: {x3:.3f} against {y3:.3f} (first.py {x2:.2f} / {y2:.2f})")
            else:
                cell["pending"].append("(ii) flicker")
            # (iii) background
            text, word = bg_text(bg.get(a), "(iii) background")
            if word == "pending":
                cell["pending"].append("(iii) background")
            else:
                cell["lines"].append(text + ("; line (ii) stands" if word is None else ""))
                if word == "MISS":
                    cell["miss"].append(text)
            cell["verdict"] = "MISS" if cell["miss"] else ("pending" if cell["pending"] else "PASS")
            res[(arm, s)] = cell
    return res


def cuts_flags(a, b):
    """RULE-CUTS rows 1-4 with their fixed floors, as a remark (the measured served spread is not re-measured here)"""
    flags = []
    if a["head"]["max_1_8"] > b["head"]["max_1_8"] + 1.0 or not (a["head"]["pulse"] < 3.0 or a["head"]["pulse"] <= b["head"]["pulse"]):
        flags.append("head")
    if any(a["fur"][t][k] < 0.9 * b["fur"][t][k] for t in ("6", "12", "24") for k in ("hair", "edge")):
        flags.append("fur")
    if any(abs(a["luma"][t]) > abs(b["luma"][t]) + 2.0 for t in ("0", "8", "24", "120")):
        flags.append("brightness")
    if any(a["flicker"][w] > 1.15 * b["flicker"][w] for w in ("sign", "leaves")):
        flags.append("flicker")
    return flags


def clip_line(short, n, pf, bd, fp):
    p16, p0 = pf[16].get(n), pf[0].get(n)
    if p16 is None and p0 is None:
        return None
    b16, b0 = bd[16].get(n, {}).get("finest"), bd[0].get(n, {}).get("finest")
    p = p16 or p0
    return (f"    {short:<10} {trio(p16 and p16['detail'], FR0)}  | {trio(p0 and p0['detail'], FR0)}   "
            f"{trio(b16)}  | {trio(b0)}   "
            f"{' / '.join(format(p['luma'][t], '+.1f') for t in FR0)}   {p['still']}%  {p['flicker']:.2f}"
            f"   {f2(fp.get(n, {}).get('sign'))} {f2(fp.get(n, {}).get('leaves'))}")


HEAD = ("    clip       detail MARGIN=16 0/8/24/120 | whole frame 0/8/24/120    finest 8/24/120 M=16 | whole"
        "        luma 0/8/24/120          still flicker  sign leaves (first.py)")


def cuts_line(short, r, b):
    fur = "  ".join(f"{r['fur'][t]['hair']:.2f}/{r['fur'][t]['edge']:.2f}" for t in ("6", "12", "24"))
    lum = " / ".join(format(r["luma"][t], "+.1f") for t in ("0", "8", "24", "120"))
    flag = ""
    if b is not None and b is not r:
        fl = cuts_flags(r, b)
        flag = "   over RULE-CUTS floor: " + ", ".join(fl) if fl else "   inside RULE-CUTS floors"
    last = f"   last {r['last_psnr']:.1f} dB" if r.get("last_psnr") is not None else ""
    return (f"    {short:<10} head {r['head']['max_1_8']:5.1f} px pulse {r['head']['pulse']:5.1f}   fur {fur}   "
            f"luma {lum}   flicker {r['flicker']['sign']:.3f} {r['flicker']['leaves']:.3f}{last}{flag}")


def set_verdict(L, S, res):
    L.append(f"  {S['title']}")
    for arm, what in S["arms"].items():
        vs = [res[(arm, s)]["verdict"] for s in S["seeds"]]
        word = "MISS" if "MISS" in vs else ("pending" if "pending" in vs else "PASS")
        L.append(f"  {arm:<4} {what}: step A {word}")
        for s in S["seeds"]:
            c = res[(arm, s)]
            L.append(f"    seed {s}: {c['verdict']}" + (f"  (pending: {', '.join(c['pending'])})" if c["pending"] else ""))
            L += ["      " + x for x in c["lines"]]


def web(R, L, short):
    """D4: the web two-pass shapes under serving's sharpen (rows for the chat; no hand-over hangs on them)"""
    pf = {m: {mg: perframe(R / "tools" / f"perframe.web.{m}.m{mg}.txt") for mg in (16, 0)} for m in ("st.sharp", "st")}
    bd = {m: {mg: bands(R / "tools" / f"bands.web.{m}.m{mg}.txt") for mg in (16, 0)} for m in ("st.sharp", "st")}
    fp = {m: first(R / "tools" / f"first.web.{m}.txt") for m in ("st.sharp", "st")}
    rows = jsonl(R / "rows.jsonl", "name")
    bg = jsonl(R / "bg" / "rows.jsonl", "label")
    L.append("")
    L.append("D. WEB TWO-PASS SHAPES WITH SERVING'S SHARPEN KEPT (D4; serving drops the sharpen on two-pass jobs today)")
    L.append("   Line: detail MARGIN=16 at 8 / 24 / 120 not under 1.20 / 1.32 / 1.22. Flicker = still-pixel flicker, sign text"
             " and leaves (3 decimals).")
    if not pf["st.sharp"][16]:
        L.append("   pending (the exports of task 1315's and task 1317's frames are still being read)")
        return

    def one(short_name, n_plain, n_sharp, served_sharp=None):
        ps, pp = pf["st.sharp"][16].get(n_sharp), pf["st"][16].get(n_plain)
        if ps is None:
            L.append(f"    {short_name}: pending")
            return None
        us = under_line(ps["detail"])
        txt = (f"    {short_name:<9} sharpened {trio(ps['detail'], FR0)}  "
               + ("ON the line" if not us else "UNDER at " + ", ".join(map(str, us))))
        if pp is not None:
            up = under_line(pp["detail"])
            txt += (f"   plain {trio(pp['detail'], FR0)}  " + ("on the line" if not up else "under at " + ", ".join(map(str, up))))
        L.append(txt)
        rs, rp = rows.get(n_sharp), rows.get(n_plain)
        more = None
        if rs and rp:
            t = "              flicker sign / leaves: sharpened {:.3f} / {:.3f}, plain {:.3f} / {:.3f}, sharpened over plain x{:.2f} / x{:.2f}".format(
                rs["flicker"]["sign"], rs["flicker"]["leaves"], rp["flicker"]["sign"], rp["flicker"]["leaves"],
                rs["flicker"]["sign"] / rp["flicker"]["sign"], rs["flicker"]["leaves"] / rp["flicker"]["leaves"])
            if served_sharp and served_sharp in rows:
                v = rows[served_sharp]["flicker"]
                q = (rs["flicker"]["sign"] / v["sign"], rs["flicker"]["leaves"] / v["leaves"])
                more = max(q) > 1.03
                t += (f"; served sharpened {v['sign']:.3f} / {v['leaves']:.3f}, arm over it x{q[0]:.2f} / x{q[1]:.2f}"
                      + ("  MORE flicker than served today" if more else "  not more than served today"))
            L.append(t)
        else:
            L.append("              flicker: pending")
        return {"under": us, "more": more}

    L.append("")
    L.append("  A2a. 4 small + 3 full, LCM (what web first+last jobs get): task 1315's frames 'v1t 2p4', seeds 44, 42, 43,")
    L.append("       against its one-pass arm 'sv' (4 Euler) from the same noise. detail MARGIN=16 at 0 / 8 / 24 / 120.")
    got = []
    for s in ("44", "42", "43"):
        got.append(one(f"W43-s{s}", f"W43-s{s}.st", f"W43-s{s}.st.sharp", f"WSV-s{s}.st.sharp"))
        ps = pf["st.sharp"][16].get(f"WSV-s{s}.st.sharp")
        if ps is not None:
            u = under_line(ps["detail"])
            L.append(f"              served one pass sharpened {trio(ps['detail'], FR0)}  "
                     + ("on the line" if not u else "under at " + ", ".join(map(str, u))))
        for lab, lead in ((f"W43-s{s}.st.sharp", "background, arm against served, both sharpened"),
                          (f"W43-s{s}.self", "background, sharpened against its own plain export")):
            if lab in bg or not short:
                L.append("              " + bg_text(bg.get(lab), lead)[0])
    if all(got):
        L.append("    A2a answer: with the sharpen kept, 4 + 3 is "
                 + ("ON the line on all three seeds" if not any(g["under"] for g in got) else
                    "UNDER the line on " + str(sum(bool(g["under"]) for g in got)) + " of 3 seeds")
                 + "; flicker against what is served today: "
                 + ("pending" if any(g["more"] is None for g in got) else
                    "more on " + str(sum(bool(g["more"]) for g in got)) + " of 3 seeds" if any(g["more"] for g in got)
                    else "not more on any seed") + ".")
    L.append("")
    L.append("  A2b. 8 small + 3 full, LCM (what web start-picture jobs get): task 1317's frames 'v1t-ex4s-10-f8-2p-s44'")
    L.append("       (/home/smarton/fasth3/data/t1317/out/v1t; one seed, no as-served one-pass clip from the same noise);")
    L.append("       its Euler twin 'f8-2e-s42' beside. /home/smarton/fasth3/data/t1299 holds no ErosMax frames.")
    for n, lab in (("W83-s44", "W83-s44"), ("W83e-s42", "W83e-s42")):
        one(lab, f"{n}.st", f"{n}.st.sharp")
        if f"{n}.self" in bg or not short:
            L.append("              " + bg_text(bg.get(f"{n}.self"), "background, sharpened against its own plain export")[0])
    if short:
        return
    L.append("")
    L.append("  Every web clip, both exports (same columns as section B):")
    for m in ("st.sharp", "st"):
        L.append(f"  {m}: {WHAT[m].replace(' (DECIDES)', '')}")
        L.append(HEAD)
        for n in ["WSV-s44", "W43-s44", "WSV-s42", "W43-s42", "WSV-s43", "W43-s43", "W83-s44", "W83e-s42"]:
            t = clip_line(n, f"{n}.{m}", pf[m], bd[m], fp[m])
            if t:
                L.append(t)
        for n in ["WSV-s44", "W43-s44", "WSV-s42", "W43-s42", "WSV-s43", "W43-s43", "W83-s44", "W83e-s42"]:
            r = rows.get(f"{n}.{m}")
            if r:
                b = rows.get(f"WSV-{n.split('-')[1]}.{m}") if n.startswith("W43") else None
                L.append(cuts_line(n, r, b))


def main(argv):
    R = Path(argv[0])
    short = "--short" in argv
    L = []
    L.append("TABLE-SHARP2P  task 1328: two passes 3 small + 1 full on the ErosMax stream clip, with serving's sharpen")
    L.append("Scene hedgehog ex4, first+last frame, 10 s 1344x768, seeds 44 and 42, same noise in a pair. Rule: RULE-SHARP2P.txt")
    L.append("(lines (i)-(iii) of 05:46 PST and the dated lines D1-D4 of 06:05 PST 12-05). Every detail row is given with")
    L.append("MARGIN=16 (a 16-pixel border left out), the whole frame beside it. Sharpen on every frame; no first-frame pin, no ToneHold.")
    L.append("")
    L.append("A. THE DECIDING EXPORT: serving's stream encode with unsharp=5:5:0.5:5:5:0 on both arms")
    results = {}
    for S in SETS:
        results[S["key"]] = decide(R, S)
        set_verdict(L, S, results[S["key"]])
        L.append("")
    if short:
        web(R, L, True)
        print("\n".join(L))
        return
    rows = jsonl(R / "rows.jsonl", "name")
    pairs = jsonl(R / "pairs.jsonl", "label")
    scores = vb(R / "vb")
    L.append("B. EVERY EXPORT, BESIDE THE RULE (no verdict). detail = the chat's perframe.py, share of the start picture;")
    L.append("   finest = bands.py finest band; MARGIN=16 first, whole frame beside.")
    for S in SETS:
        for mode in MODES:
            tag = S["tag"] + mode
            pf = {mg: perframe(R / "tools" / f"perframe.{tag}.m{mg}.txt") for mg in (16, 0)}
            bd = {mg: bands(R / "tools" / f"bands.{tag}.m{mg}.txt") for mg in (16, 0)}
            fp = first(R / "tools" / f"first.{tag}.txt")
            L.append("")
            L.append(f"  {S['key'].upper()} set, {mode}: {WHAT[mode]}" + ("" if pf[16] else "   pending"))
            if not pf[16]:
                continue
            L.append(HEAD)
            for s in S["seeds"]:
                for arm in [S["base"], *S["arms"]]:
                    t = clip_line(f"{arm}-s{s}", f"{arm}-s{s}.{mode}", pf, bd, fp)
                    if t:
                        L.append(t)
            L.append("    RULE-CUTS rows on this export: head move frames 1-8 (px) and pulse; fur window hair/edge at 6, 12, 24;"
                     " brightness 0/8/24/120; flicker sign/leaves (3 decimals); last frame PSNR to the last picture")
            for s in S["seeds"]:
                b = rows.get(f"{S['base']}-s{s}.{mode}")
                for arm in [S["base"], *S["arms"]]:
                    r = rows.get(f"{arm}-s{s}.{mode}")
                    if r is not None:
                        L.append(cuts_line(f"{arm}-s{s}", r, None if arm == S["base"] else b))
            if any(f"{arm}-s{s}.{mode}" in pairs for arm in S["arms"] for s in S["seeds"]):
                L.append("    first pass against served, same export: " + "; ".join(
                    f"{arm} s{s} {pairs[k]['psnr']:.2f} dB PCC {pairs[k]['pcc']:.3f}" for arm in S["arms"] for s in S["seeds"]
                    if (k := f"{arm}-s{s}.{mode}") in pairs))
            if mode == "st.sharp":
                got = [(arm, s, v) for s in S["seeds"] for arm in [S["base"], *S["arms"]]
                       if (v := scores.get(f"{arm}-s{s}.{mode}"))]
                L.append("    VBench subject / background / imaging: " + ("; ".join(
                    f"{arm} s{s} {v['subject_consistency']:.4f} / {v['background_consistency']:.4f} / {v['imaging_quality']:.4f}"
                    for arm, s, v in got) if got else "pending"))
    # the line and the Console clips
    L.append("")
    L.append("C. THE LINE (D1): TT Console LightX2V's own row with the 16-pixel border left out, less 0.05 = 1.20 / 1.32 / 1.22")
    L.append("   at frames 8 / 24 / 120. Console's row both ways, by this task's own read of /home/smarton/chat-run/cb/b1/ttc-s*.mp4:")
    pc = {mg: perframe(R / "tools" / f"perframe.console.m{mg}.txt") for mg in (16, 0)}
    bc = {mg: bands(R / "tools" / f"bands.console.m{mg}.txt") for mg in (16, 0)}
    names = [f"ttc-s{s}" for s in ("44", "42", "43")]
    L.append("    clip             detail MARGIN=16 8/24/120 | whole frame      finest 8/24/120 M=16 | whole")
    for n in names:
        if n in pc[16]:
            L.append(f"    {'Console ' + n:<16} {trio(pc[16][n]['detail'])}   | {trio(pc[0].get(n, {}).get('detail'))}   "
                     f"{trio(bc[16].get(n, {}).get('finest'))}  | {trio(bc[0].get(n, {}).get('finest'))}")
    for mg in (16, 0):
        if all(n in pc[mg] for n in names):
            mean = {t: sum(pc[mg][n]["detail"][t] for n in names) / 3 for t in FR}
            same = all(abs(round(mean[t], 2) - CONSOLE_SAID[mg][t]) < 0.011 for t in FR)
            L.append(f"    mean of the three seeds, {'MARGIN=16 ' if mg else 'whole frame'}: {trio(mean)}   the update of 05:40 PST says "
                     f"{trio(CONSOLE_SAID[mg])}: " + ("the same" if same else "DIFFERS (the update's figures stand, D1)"))
    for n in names:
        r = rows.get(n)
        if r:
            L.append(f"    Console {n} RULE-CUTS rows: head {r['head']['max_1_8']:.1f} px pulse {r['head']['pulse']:.1f}; "
                     f"luma {' / '.join(format(r['luma'][t], '+.1f') for t in ('0', '8', '24', '120'))}; "
                     f"flicker {r['flicker']['sign']:.3f} {r['flicker']['leaves']:.3f}")
    web(R, L, False)
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])

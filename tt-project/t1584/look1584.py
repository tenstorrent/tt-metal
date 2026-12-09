#!/usr/bin/env python3
"""Task 1584, CPU only: task 1526's picture measures (qual1526.sh) for an ON/OFF pair of text clips at a frame size
that need not be 1344x768. No tool is edited. A tool that hardcodes 1344x768 is imported here with its W and H set to
the clip's size (the rows file says which); the size-free tools are run unchanged by look1584.sh.

  look1584.py check W H N CLIP.yuv CLIP.json     -> JSON on stdout; exit 1 unless the file is N whole WxH yuv420p frames,
                                                    its rows fit width W (not another WxH of the same area) and the
                                                    record's frames_shape says the same
  look1584.py steps OUT.json W H S.yuv ARM.yuv   t1429/steps1429.py rows OUT.json S.yuv ARM.yuv - -, the module imported
                                                    and its W, H overridden (its own code computes every number)
  look1584.py raw W H CLIP.yuv OUT.mp4           t1345/measure1345.py export --arms raw: its encode() with W, H overridden
  look1584.py pulse W H OUT.jsonl LIST           t1438/pulse1432.py read, W and H overridden: the still region only (its
                                                    FUR and SIGN windows are fixed places of 1344x768: not read)
  look1584.py same A.json B.json                 "same" when the two JSON files hold equal values, else the keys that differ
  look1584.py table LOOKDIR TOK W H N ON OFF     the rows file on stdout (row | ON | OFF | threshold | HOLD/MISS/n/a)
"""
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

T = Path(__file__).resolve().parents[1]
SIZES = [(1344, 768), (1536, 672), (768, 1344)]


def load(rel, w, h):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, T / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.W, m.H = int(w), int(h)
    return m


def check(w, h, n, yuv, rec):
    w, h, n = int(w), int(h), int(n)
    fs = w * h * 3 // 2
    size = os.path.getsize(yuv)
    j = json.load(open(rec))
    j = j[0] if isinstance(j, list) else j
    r = {"yuv": yuv, "size": [w, h], "frames": n, "bytes": size, "bytes_wanted": n * fs, "bytes_ok": size == n * fs,
         "frames_shape": j.get("frames_shape"), "shape_ok": j.get("frames_shape") == [n, h * 3 // 2, w], "request": j.get("request"),
         "job": j.get("job"), "tree": j.get("tree"), "bucket": j.get("bucket"), "forwards": j.get("forwards"), "seed": j.get("seed"),
         "noise_video": (j.get("noise_sha256") or {}).get("video") if isinstance(j.get("noise_sha256"), dict) else j.get("noise_sha256")}
    if r["bytes_ok"]:
        # the three sizes have the same area, so the byte count cannot tell them apart: the mean |row - row above| of
        # the luma is lowest at the true width
        v = np.memmap(yuv, np.uint8, "r")
        fit = {}
        for cw, ch in sorted(set(SIZES + [(w, h)])):
            if cw * ch != w * h:
                continue
            tot = 0.0
            for i in (0, n // 2, n - 1):
                y = np.asarray(v[i * fs : i * fs + w * h]).reshape(ch, cw).astype(np.int16)
                tot += float(np.abs(y[1:] - y[:-1]).mean())
            fit[f"{cw}x{ch}"] = round(tot / 3, 3)
        r["row_fit"] = fit
        r["geometry_ok"] = min(fit, key=fit.get) == f"{w}x{h}"
    r["ok"] = bool(r["bytes_ok"] and r["shape_ok"] and r.get("geometry_ok"))
    print(json.dumps(r))
    if not r["ok"]:
        print(json.dumps(r), file=sys.stderr)
        sys.exit(1)


def steps(out, w, h, s_yuv, a_yuv):
    load("t1429/steps1429.py", w, h).rows(out, s_yuv, a_yuv, "-", "-")


def raw(w, h, yuv, out):
    m = load("t1345/measure1345.py", w, h)
    src = np.fromfile(yuv, np.uint8).reshape(-1, m.H * 3 // 2, m.W)  # cmd_export's read; --arms raw encodes it as it is
    m.encode(src, out)
    print(json.dumps({"clip": os.path.basename(yuv)[:-4], "arm": "raw", "frames": int(src.shape[0]), "size": [m.W, m.H],
                      "encoder": " ".join(m.X264), "out": out}), flush=True)


def pulse(w, h, out, lst):
    P = load("t1438/pulse1432.py", w, h)
    for line in open(lst):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, model, fwd, path = line.split("|")
        y = P.luma(path)
        mask = P.still_mask(y)
        row = {"name": name, "model": model, "forwards": fwd, "clip": path, "frames": int(len(y)), "size": [P.W, P.H],
               "still_pct": round(100 * float(mask.mean()), 1), "still_pixels": int(mask.sum())}
        row["still"] = P.region(P.series(y, mask=mask)) if mask.sum() > 2000 else None  # read()'s own line
        row["fur"] = row["sign"] = None
        row["windows"] = "not read: FUR and SIGN are fixed places of 1344x768"
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(name, "frames", len(y), "still %.1f%%" % row["still_pct"], flush=True)


def same(a, b):
    x, y = (json.loads(Path(p).read_text().splitlines()[-1]) for p in (a, b))
    diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
    print("same" if not diff else "DIFFER in " + ", ".join(f"{k} ({x.get(k)} / {y.get(k)})" for k in diff))


def table(look, tok, w, h, n, on, off):
    w, h, n = int(w), int(h), int(n)
    L = Path(look)
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    base = (w, h) == (1344, 768)

    def jload(p):
        try:
            v = json.load(open(p))
            return v[0] if isinstance(v, list) and v else v
        except Exception:
            return None

    def jlines(p):
        try:
            return [json.loads(x) for x in open(p) if x.strip().startswith("{")]
        except Exception:
            return []

    def text(p):
        try:
            return open(p).read()
        except Exception:
            return ""

    def clip(label):
        name, r = f"{label}-{tok}", {}
        m = jload(L / "method" / f"{name}-raw.json") or {}
        r["text"], r["leaves"], r["still_share"] = m.get("static_text"), m.get("static_leaves"), m.get("still_share")
        r["still"] = m.get("static_still") if m.get("static_still") == m.get("static_still") else None  # nan: no still pixel
        r["method_size"] = m.get("size")
        pu = jlines(L / "pulse" / f"{name}.jsonl")
        if pu:
            r["pulse"] = (pu[-1].get("still") or {}).get("amp")
            r["still_pct"] = pu[-1].get("still_pct")
            r["pulse_why"] = None if pu[-1].get("still") else f"pulse1432: under 2000 still pixels in this clip (still {pu[-1].get('still_pct')}%)"
        c = text(L / "cadence" / f"{name}-raw.txt")
        g = re.search(r"held (\d+)%", c)
        if g:
            r["held"] = float(g.group(1))
        g = re.search(r"pulse ([\d.]+)", c)
        if g:
            r["cad_pulse"] = float(g.group(1))
        b = jlines(L / "bgkept" / f"{name}-raw.json")
        if b:
            r["kept_min"] = b[-1].get("kept_min")
            r["kept4"] = [b[-1].get(k) for k in ("kept_25", "kept_50", "kept_75", "kept_100")]
        s = jload(L / "steps" / f"{name}.json") or {}
        for k in ("max_over_median", "step_median", "step_max", "step_max_at", "frames", "pcc_vs_S", "psnr_vs_S_mean"):
            r[k] = s.get(k)
        r["check"] = jload(L / "check" / f"{name}.json") or {}
        return r

    A, B = clip(on), clip(off)
    WHY = {"text": "no method.py output", "leaves": "no method.py output", "still": "no method.py output, or no still pixel",
           "pulse": "no pulse1432.py output", "held": "no cadence.py output", "kept_min": "no bgkept.py output",
           "max_over_median": "no steps output"}

    def ok(kind, x, p, d):
        if kind == "ratio":
            return p <= x * d + 1e-9
        if kind == "le":
            return p <= d + 1e-9
        return round(p - d, 6) >= -x  # ge: p not lower than d by more than x

    rows = []

    def line(name, a, b, thr, verdict, note=None):
        rows.append(f"{name:<46}| {a:>9} | {b:>9} | {thr:<40} | {verdict}" + (f"   [{note}]" if note else ""))

    def emit(name, key, nd, kind=None, x=None, thr="posted, no threshold", note=None):
        p, d = A.get(key), B.get(key)
        if p is None or d is None:
            why = A.get(key + "_why") or B.get(key + "_why") or WHY.get(key, "no tool output")
            return line(name, "n/a" if p is None else f"{p:.{nd}f}", "n/a" if d is None else f"{d:.{nd}f}", thr, "n/a" if kind else "-",
                        "n/a: " + why + ("; " + note if note else ""))
        line(name, f"{p:.{nd}f}", f"{d:.{nd}f}", thr, ("HOLD" if ok(kind, x, p, d) else "MISS") if kind else "-", note)

    # method.py's two windows as the tool itself places them at this size (its win(): x by w/1344, y by h/768, side by w/1344)
    sx, sy = w / 1344.0, h / 768.0
    wins = {}
    for k, (x0, y0, S) in (("text", (1150, 300, 192)), ("leaves", (0, 270, 192))):
        a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx)
        wins[k] = (a, b, q, a + q <= w and b + q <= h)

    def wnote(k):
        a, b, q, inside = wins[k]
        if base:
            return f"window x {a} y {b} side {q}: the rule's own window"
        return (f"window x {a} y {b} side {q}, placed by the tool itself at {w}x{h}: " + ("inside the frame, so computable; " if inside else "NOT whole inside the frame; ")
                + "another part of the picture than at 1344x768, read ON against OFF at this size only")

    emit("1 FLICKER static_text window (method)", "text", 3, "ratio", 1.03, "ON <= 1.03 x OFF", wnote("text"))
    emit("1 FLICKER static_leaves window (method)", "leaves", 3, "ratio", 1.03, "ON <= 1.03 x OFF", wnote("leaves"))
    emit("1 beside: static_still (method)", "still", 3, thr="posted: all still pixels",
         note=f"still share of the frame ON {A.get('still_share')} OFF {B.get('still_share')}")
    emit("2 PULSE still amp (pulse1432)", "pulse", 4, "le", None, "ON not higher than OFF",
         None if base else "the tool imported with W, H overridden (look1584.py pulse)")
    emit("3 HELD FRAMES % (cadence)", "held", 1, "le", None, "ON not higher than OFF",
         f"cadence.py's 'pulse' beside: ON {A.get('cad_pulse')} OFF {B.get('cad_pulse')}")
    hn = None
    if A.get("max_over_median") is not None and B.get("max_over_median") is not None:
        hn = ("beside, the base rule's absolute 1.61: " + ", ".join(f"{nm} {v['max_over_median']:.3f} {'under' if v['max_over_median'] < 1.61 else 'NOT under'} 1.61 (largest step into frame {v['step_max_at']}, median {v['step_median']})"
                                                                    for nm, v in (("ON", A), ("OFF", B)))
              + ("" if base else "; steps1429.py's own code, W, H overridden (look1584.py steps)"))
    emit("8 PAN hitch: max step / median (steps1429)", "max_over_median", 3, "ratio", 1.25, "ON <= 1.25 x OFF", hn)
    kn = None
    if A.get("kept4") and B.get("kept4"):
        kn = f"at 25/50/75/100% of the clip: ON {A['kept4']} OFF {B['kept4']}" + ("" if base else f"; the tool resizes every clip to 448x256 itself, so at {w}x{h} the picture is squeezed (aspect not kept), ON and OFF alike")
    emit("8 PAN background kept_min (bgkept)", "kept_min", 3, "ge", 0.02, "ON not lower than OFF by over 0.02", kn)

    r = (jlines(L / "bg" / f"{on}-vs-{off}-{tok}.jsonl") or [None])[-1]
    rh = int(round(h * 1344 / w / 2)) * 2
    bnote = None if base else f"the tool scales every clip to 1344 px wide itself: read at 1344x{rh}, px figures are px of that size"
    if not r or not r.get("valid") or r.get("ratio_own") is None:
        why = ("no bgstab.py output" if not r else "bgstab: " + (r.get("why") or "; ".join(f"{k}: {(r.get(k) or {}).get('why')}" for k in ("dense", "arm") if (r.get(k) or {}).get("why")) or "pair not valid")
               if not r.get("valid") else "bgstab: no own-mask figure of ON")
        line("BACKGROUND ratio_own, ON over OFF (bgstab)", "n/a", "-", "at most 1.10", "n/a", "n/a: " + why + ("; " + bnote if bnote else ""))
        line("  bgstab valid flag / outside the rule", "n/a", "-", "outside: ratio-1 > 0.3 or share < 0.7x", "n/a")
        if r and r.get("dense") and r.get("arm"):
            d, a = r["dense"], r["arm"]
            line("  static_frac", f"{a.get('static_frac')}", f"{d.get('static_frac')}", "ON >= 0.7 x OFF (where OFF >= 0.15)", "-", f"mask_frac ON {a.get('mask_frac')} OFF {d.get('mask_frac')}")
    else:
        d, a = r["dense"], r["arm"]
        own = a.get("own", {})
        share_out = d["static_frac"] >= 0.15 and a["static_frac"] < 0.7 * d["static_frac"]
        out = r["ratio_own"] - 1 > 0.3 or share_out
        line("BACKGROUND ratio_own, ON over OFF (bgstab)", f"{r['ratio_own']:.3f}", "-", "at most 1.10, not outside",
             "HOLD" if r["ratio_own"] <= 1.10 and not out else "MISS",
             f"ON in its own mask over OFF in OFF's; ON in OFF's mask: ratio_mean {r.get('ratio_mean')}, mask overlap {a.get('mask_iou')}; frames {d.get('stride')} apart, {d.get('pairs')} frame pairs"
             + ("; " + bnote if bnote else "") + "; rule 1526 posts this row on the tracking shot (decides on sc1)")
        line("  bgstab valid flag / outside the rule", "valid", "valid", "outside: ratio-1 > 0.3 or share < 0.7x", "OUTSIDE" if out else "not outside")
        line("  swim px a frame (ON own mask / OFF)", f"{own.get('swim_mean', float('nan')):.3f}", f"{d['swim_mean']:.3f}", "posted, no threshold", "-")
        cd, ca = d.get("cam_px", 0), own.get("cam_px", a.get("cam_px", 0))
        cam_note = None if min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * max(min(cd, ca), 1e-6) else "under 0.5 or over 3x apart: task 1525's sheet would not count the pair"
        line("  camera px a frame", f"{ca:.2f}", f"{cd:.2f}", "posted, no threshold", "-", cam_note)
        line("  static_frac", f"{a['static_frac']:.3f}", f"{d['static_frac']:.3f}", "ON >= 0.7 x OFF (where OFF >= 0.15)",
             "MISS" if share_out else "HOLD", None if d["static_frac"] >= 0.15 else "OFF's share is under 0.15: the share rule does not bind")

    ca, cb = A["check"], B["check"]
    print(f"LOOK rows, task 1584: {tok}. Written {time.strftime('%Y-%m-%d %H:%M %Z')} by tt-project/t1584/look1584.sh (CPU only; task 1526's tools as qual1526.sh calls them).")
    print(f"size {w}x{h}, {n} frames, 24 fps ({n / 24:.2f} s), one seed (44), text alone, tracking shot (prompt key mo)")
    for nm, lab, c in (("ON ", on, ca), ("OFF", off, cb)):
        print(f"{nm} = {lab}: job {c.get('job')}, bucket {c.get('bucket')}, forwards {c.get('forwards')}, tree {str(c.get('tree'))[:12]}, noise {str(c.get('noise_video'))[:12]}; "
              f"size check {'ok' if c.get('ok') else 'NOT OK'} ({c.get('bytes')} bytes = {n} x {w} x {h} x 1.5: {c.get('bytes_ok')}; record frames_shape {c.get('frames_shape')}: {c.get('shape_ok')}; "
              f"mean |row - row above| by width {c.get('row_fit')}, lowest at {w}x{h}: {c.get('geometry_ok')})")
        print(f"      frames {c.get('yuv')}")
    print(f"start noise of ON and OFF: {'equal' if ca.get('noise_video') and ca.get('noise_video') == cb.get('noise_video') else 'NOT EQUAL or not read: the pair is no row'}; "
          f"first pass beside (steps): luma PSNR ON against OFF {A.get('psnr_vs_S_mean')} dB, PCC of the frames {A.get('pcc_vs_S')} (two samples of the prompt: decides nothing)")
    print("Rule: /home/smarton/fasth3/private/flash/RULE-port-add-1526.txt, a text cell: lines 1, 2, 3, 8 and the background row; OFF in the place of 'served'.")
    print("Every verdict is a ONE-SEED read (the rule reads three-seed means). n/a = not computed, the reason in the row's brackets.")
    if base:
        print("Tools at 1344x768: every tool run unchanged, as qual1526.sh runs it.")
    else:
        print(f"Tools at {w}x{h}: cadence.py, bgkept.py, method.py and bgstab.py run UNCHANGED (they read the clip's size; what each does with it is in its row).")
        print("  steps1429.py, measure1345.py (the raw export) and pulse1432.py hardcode 1344x768 (the three sizes have the same area, so they would read")
        print("  sheared frames without an error): tt-project/t1584/look1584.py imports each with W, H set to the clip's size; their own code computes the numbers.")
        print("  No clip was scaled or cropped by this task; the two resizes named in rows 8 (bgkept) and BACKGROUND are the tools' own.")
    v = text(L / "valid" / "VALID.txt").strip()
    print("Check of look1584.py steps against steps1429.py itself at 1344x768: " + ("; ".join(v.splitlines()) if v else "not run yet (look/valid/VALID.txt)"))
    print(f"Raw tool outputs: {L}/ (clips, steps, method, cadence, bgkept, pulse, bg, bgviz, check, log)\n")
    print(f"{'row (tool)':<46}| {'ON':>9} | {'OFF':>9} | {'threshold of the rule':<40} | HOLD/MISS/n/a (one-seed read)")
    print("\n".join(rows))
    print("9 NO NEW ARTIFACT BY EYE: n/a [by eye, no number: not read here]")
    cm = text(L / "log" / f"{on}-vs-{off}-{tok}.cmds").splitlines()
    print("\nCommands as run (each through tt-project/harness/bin/fasth3-cpu: one process at a time, nice 19, 4 threads; PY = python_env/bin/python -I):")
    seen = set()
    for c in cm:
        if c not in seen:
            seen.add(c)
            print("  " + c)


if __name__ == "__main__":
    {"check": check, "steps": steps, "raw": raw, "pulse": pulse, "same": same, "table": table}[sys.argv[1]](*sys.argv[2:])

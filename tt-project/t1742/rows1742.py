"""Task 1713: the reader and judge behind rows1742.sh (one low-res-first arm against the stock clips of its own job).
Model-free and no measure of its own: it parses what the tools printed and applies tt-project/t1713/RULE.txt
(lines S, B, P, V, A and the addendum of 00:25 PST 12-13 (arm H1)). The parsing of each tool's output and the threshold
reads (ratio, not higher, not lower by, within) are those of tt-project/t1700/qual1700.sh.

  rows1742.py put CACHE.jsonl MEASURE KEY TOOL_OUTPUT   parse one tool's output, append one line to the cache
  rows1742.py judge ARM CLIPS_DIR ARM_DIR               records + cache + VB logs -> ARM_DIR/ROWS-<arm>.md (and stdout)
"""
import json
import os
import re
import sys
import time

SEEDS = (44, 42, 43)
ARMS = {  # arm: (forwards at the small size, scale, words)
    "h1": ("2", "1/2", "2 forwards at 1/2, hand-over at sigma[1] (0.825), 4 full size on grid steps 1-4, the last grid step dropped"),
}
TWIN = ("9e4ba95f7a2ecf18", "0b9816e082610250")  # RULE.txt addendum 20:45: stock seed 44, latent and frames
BOX, BUILD, TARGET = "yyz2-c21u08", "f1d42f712847", 8.0  # box and build as the addendum names them
VB_DIMS = (("imaging_quality", 0.004), ("motion_smoothness", 0.001))
HELD, MISSED, NOTM, PEND = "held", "MISSED", "not measured", "pending"


def jload(p):
    try:
        v = json.load(open(p))
        return v[0] if isinstance(v, list) and v else v
    except Exception:
        return None


def jlines(txt):
    out = []
    for x in txt.splitlines():
        if x.strip().startswith("{"):
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------------------------------------------------- put
def parse(measure, txt):
    if measure == "method":  # chat-run/method.py OUT.json: a list, one row a clip
        r = json.loads(txt)
        r = r[0] if isinstance(r, list) else r
        return {"static_text": r["static_text"], "static_leaves": r["static_leaves"], "static_still": r.get("static_still")}
    if measure == "pulse":  # t1438/pulse1432.py read: one json line a clip
        r = jlines(txt)[-1]
        st = r.get("still")
        why = None if st else "pulse1432.py: under 2000 still pixels in this clip"
        return {"pulse": st["amp"] if st else None, "still_pct": r.get("still_pct"), "why": why}
    if measure == "cadence":  # chat-run/cadence.py stdout
        return {"held": float(re.search(r"held (\d+)%", txt).group(1))}
    if measure == "perframe":  # chat-run/perframe.py stdout: frame / detail lines
        L = txt.splitlines()
        fr = [x for x in L if x.strip().startswith("frame")][0].split(":", 1)[1].split()
        de = [x for x in L if x.strip().startswith("detail")][0].split(":", 1)[1].split()
        return {"fur" + f: float(v) for f, v in zip(fr, de)}
    if measure == "dark":  # chat-run/dark.py stdout: the mean Y / U / V line
        out = {}
        for line in txt.splitlines():
            if "mean Y" in line:
                for f, y in re.findall(r"f(\d+) ([\d.]+)/", line):
                    out["Y" + f] = float(y)
        return out
    if measure == "steps":  # t1429/steps1429.py rows OUT.json
        r = jlines(txt)[-1]
        keys = ("frames", "psnr_first_vs_start_picture", "psnr_last_vs_last_picture", "psnr_vs_S_mean", "psnr_vs_S_min", "pcc_vs_S")
        return {k: r.get(k) for k in keys}
    if measure == "audio":  # audio1713k.py stdout
        r = jlines(txt)[-1]
        r.pop("clip", None)
        return r
    if measure == "bg":  # t990/bgstab.py --pairs --out: one json line a pair
        r = jlines(txt)[-1]
        d, a = r.get("dense") or {}, r.get("arm") or {}
        return {
            "valid": bool(r.get("valid")), "ratio_own": r.get("ratio_own"), "ratio_mean": r.get("ratio_mean"), "why": r.get("why"),
            "swim_stock": d.get("swim_mean"), "swim_arm_own": (a.get("own") or {}).get("swim_mean"), "mask_iou": a.get("mask_iou"),
            "static_frac_stock": d.get("static_frac"), "static_frac_arm": a.get("static_frac"), "stride": d.get("stride"),
            "cam_px_stock": d.get("cam_px"),
        }  # fmt: skip
    if measure == "crisp":  # sharp-chili/crisp.py OUT.jsonl: labels D (stock) and P (arm); band c, frames 1..end
        out = {}
        for row in jlines(txt):
            if row.get("label") in ("D", "P"):
                o = {}
                for w in ("eyes", "quill", "head"):
                    v = [x for x in row["win"][w]["c"][1:] if x == x]
                    o[w] = sum(v) / len(v) if v else None
                out[row["label"]] = o
        return out if len(out) == 2 else {}
    raise SystemExit(f"rows1742.py put: unknown measure {measure}")


def put(cache, measure, key, path):
    try:
        row = parse(measure, open(path, errors="replace").read())
    except SystemExit:
        raise
    except Exception as e:
        print(f"rows1742.py put: {measure} output not understood ({type(e).__name__}: {e})"[:300], file=sys.stderr)
        return 1
    if not row:
        print(f"rows1742.py put: {measure} output holds no value", file=sys.stderr)
        return 1
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    row = {"k": key, "measure": measure, "at": time.strftime("%m-%d %H:%M PST"), **row}
    with open(cache, "a") as f:
        f.write(json.dumps(row) + "\n")
    return 0


# -------------------------------------------------------------------------------------------------------- judge
def ok(kind, x, p, d):
    """qual1700.sh's read. ratio: p <= x * d; le: p <= d; gt: p not lower than d by x or more; ge: p not lower
    than d by more than x; abs: within x"""
    if kind == "ratio":
        return p <= x * d + 1e-9
    if kind == "le":
        return p <= d + 1e-9
    df = round(p - d, 6)
    return df > -x if kind == "gt" else df >= -x if kind == "ge" else abs(df) <= x


P_LINES = [  # (line, [(row title, measure, field, decimals, kind, x)], bar)
    ("1 FLICKER", [
        ("static_text (method.py)", "method", "static_text", 3, "ratio", 1.03),
        ("static_leaves (method.py)", "method", "static_leaves", 3, "ratio", 1.03),
    ], "arm at most 1.03 x stock"),
    ("2 PULSE", [("still-pixel amp (pulse1432.py read)", "pulse", "pulse", 4, "le", None)], "not higher than stock"),
    ("3 HELD FRAMES", [("held steps % (cadence.py)", "cadence", "held", 0, "le", None)], "not higher than stock"),
    ("4 FUR", [(f"detail frame {f} (perframe.py, 100,330,320,240)", "perframe", f"fur{f}", 2, "gt", 0.10) for f in (8, 24, 120)],
     "not lower by 0.10 or more"),
    ("5 EYES", [("thin lines, eyes (crisp.py band c, all)", "crisp", "eyes", 3, "gt", 0.10)], "not lower by 0.10 or more"),
    ("6 LUMA", [(f"mean Y frame {f} (dark.py)", "dark", f"Y{f}", 1, "abs", 1.0) for f in (0, 8, 24, 120)],
     "within 1.0 grey of stock"),
    ("7 FRAME 0 AND LAST", [
        ("frame 0 vs start picture, luma PSNR dB (steps1429.py)", "steps", "psnr_first_vs_start_picture", 2, "ge", 1.0),
        ("last frame vs last picture, luma PSNR dB (steps1429.py)", "steps", "psnr_last_vs_last_picture", 2, "ge", 1.0),
    ], "not more than 1.0 dB under stock"),
]  # fmt: skip


def judge(arm, clips, armdir):
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    if arm not in ARMS:
        raise SystemExit(f"rows1742.py judge: arm {arm} is not one of {', '.join(ARMS)}")
    name = {s: {"stock": f"t1742-{arm}-ex4s-n243-f6-e-s{s}", "arm": f"t1742-{arm}-ex4s-n243-f6-e-s{s}-{arm}"} for s in SEEDS}
    rec, missing = {}, []
    for s in SEEDS:
        for side in ("stock", "arm"):
            base = os.path.join(clips, name[s][side])
            have = [e for e in ("mp4", "json") if os.path.isfile(f"{base}.{e}") and os.path.getsize(f"{base}.{e}") > 0]
            r = jload(base + ".json") if len(have) == 2 else None
            rec[s, side] = r if r and r.get("frames_sha256") else None
            if rec[s, side] is None:
                gone = [e for e in ("mp4", "json") if e not in have] or ["json has no frames_sha256"]
                missing.append(f"seed {s} {side}: {name[s][side]} ({', '.join(gone)})")
    cache = {}
    try:
        for row in jlines(open(os.path.join(armdir, "measures.jsonl"), errors="replace").read()):
            cache[row.get("k")] = row
    except FileNotFoundError:
        pass
    notool = {}  # rows1742.sh: measure <tab> reason, for a tool that is not on this host
    try:
        for ln in open(os.path.join(armdir, "log", "why.tsv"), errors="replace"):
            if "\t" in ln:
                notool[ln.split("\t", 1)[0]] = ln.split("\t", 1)[1].strip()
    except FileNotFoundError:
        pass

    def sha(s, side):
        return rec[s, side]["frames_sha256"][:16]

    def meas(measure, s, side):
        """the cache line of a measure for one clip (side stock / arm) or for the pair (bg, crisp), or a reason"""
        pair = measure in ("bg", "crisp") or (measure == "steps" and side == "arm")
        need = ("stock", "arm") if pair else (side,)
        gone = [x for x in need if rec[s, x] is None]
        if gone:
            return "the " + " and ".join(gone) + " clip is missing"
        if pair:
            k = f"{measure}|{name[s]['stock']}+{name[s]['arm']}|{sha(s, 'stock')}+{sha(s, 'arm')}"
        else:
            k = f"{measure}|{name[s][side]}|{sha(s, side)}"
        return cache.get(k) or notool.get(measure) or f"no {measure} row in the cache (tool failed or not run yet: log/{measure}.log)"

    def val(measure, field, s, side):
        m = meas(measure, s, side)
        if isinstance(m, str):
            return m
        if measure == "crisp":
            m = m.get("P" if side == "arm" else "D") or {}
        v = m.get(field)
        return v if v is not None else (m.get("why") or f"{measure}: no {field} in the tool's output")

    out, tab = [], []
    T = lambda *c: tab.append("| " + " | ".join(str(x) for x in c) + " |")  # noqa: E731
    mean = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    notes = []  # reasons of what is not measured

    # ---- checks: the twin, the noise, the arm's form
    r44 = rec[44, "stock"]
    if r44 is None:
        twin, twin_txt = None, "not checked: the stock seed-44 clip is missing"
    else:
        got = (str(r44.get("latent_sha256"))[:16], r44["frames_sha256"][:16])
        twin = got == TWIN
        twin_txt = f"latent {got[0]} frames {got[1]}: " + ("equal to its blx04 twin, the rows count" if twin else f"NOT its blx04 twin ({TWIN[0]} / {TWIN[1]}): no row counts")
    noise = {}
    for s in SEEDS:
        a, b = rec[s, "stock"], rec[s, "arm"]
        noise[s] = None if not (a and b) else bool(a.get("noise_sha256")) and a.get("noise_sha256") == b.get("noise_sha256")
    form_bad = []
    for s in SEEDS:
        a, b = rec[s, "arm"], rec[s, "stock"]
        if a and [str(x) for x in (a.get("lowres") or [])][:2] != list(ARMS[arm][:2]):
            form_bad.append(f"seed {s} arm clip: lowres {a.get('lowres')}, the rule's {arm} is {list(ARMS[arm][:2])}")
        if b and b.get("lowres"):
            form_bad.append(f"seed {s} stock clip: lowres {b.get('lowres')}, stock has none")
    some = next((rec[s, x] for s in SEEDS for x in ("arm", "stock") if rec[s, x]), None) or {}
    tree = str(some.get("tree") or "?")[:12]
    on_box = "c21u08" in str(some.get("start_picture") or some.get("end_picture") or "")
    loads = [rec[s, x]["host"]["load1"] for s in SEEDS for x in ("stock", "arm") if rec[s, x] and (rec[s, x].get("host") or {}).get("load1") is not None]

    # ---- S
    cold = {}
    for s in SEEDS:
        why = []
        for side in ("stock", "arm"):
            r = rec[s, side]
            if r is None:
                why.append(f"{side} clip missing")
            elif r.get("first_of_kind_in_process") or r.get("warm_up_clip"):
                why.append(f"{side} clip is its process's first of a kind" if not r.get("warm_up_clip") else f"{side} clip is a warm-up")
        cold[s] = "; ".join(why)
    steady = [s for s in SEEDS if not cold[s]]
    call = lambda s, side: rec[s, side]["call_s"]  # noqa: E731
    T("row", *(f"seed {s}" for s in SEEDS), "mean", "bar", "state")
    T("---", "---", "---", "---", "---", "---", "---")
    cell = lambda s, side: "missing" if rec[s, side] is None else f"{call(s, side):.3f}" if not cold[s] else f"({call(s, side):.3f} cold)"  # noqa: E731
    s_stock, s_arm = mean([call(s, "stock") for s in steady]), mean([call(s, "arm") for s in steady])
    saved = None if not steady else s_stock - s_arm
    S = NOTM if saved is None else HELD if saved >= 0.15 - 1e-9 else MISSED
    if saved is None:
        notes.append("S: no seed has a steady stock and a steady arm clip (" + "; ".join(f"seed {s}: {cold[s]}" for s in SEEDS) + ")")
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    T("S stock, s a clip", *(cell(s, "stock") for s in SEEDS), f3(s_stock), "", "")
    T(f"S arm {arm}, s a clip", *(cell(s, "arm") for s in SEEDS), f3(s_arm), "", "")
    T("S saved, s a clip", *((f"{call(s, 'stock') - call(s, 'arm'):.3f}" if not cold[s] else "no row") for s in SEEDS), f3(saved),
      "at least 0.15 (mean of the steady seeds)", S + (f" ({len(steady)} steady seed{'s' * (len(steady) != 1)})" if steady else ""))  # fmt: skip
    ld = lambda s, side: "-" if rec[s, side] is None else f"{rec[s, side]['host']['load1']:.1f}" + (" (over 16)" if rec[s, side]["host"]["load1"] > 16 else "")  # noqa: E731
    T("1-minute host load, stock / arm", *(f"{ld(s, 'stock')} / {ld(s, 'arm')}" for s in SEEDS), "", "shown", "")

    # ---- B
    bcells, bvals, bst = [], {}, {}
    for s in SEEDS:
        m = meas("bg", s, "arm")
        if isinstance(m, str) or not m.get("valid") or m.get("ratio_own") is None:
            why = m if isinstance(m, str) else "bgstab.py: " + (m.get("why") or "no ratio_own (no textured static background in a mask)")
            bcells.append("not measured")
            bst[s] = None
            notes.append(f"B seed {s}: {why}")
        else:
            bvals[s] = m["ratio_own"]
            bst[s] = m["ratio_own"] <= 1.10 + 1e-9
            bcells.append(f"{m['ratio_own']:.3f}" + ("" if bst[s] else "*"))
    B = MISSED if any(v is False for v in bst.values()) else HELD if all(bst.values()) else NOTM
    T("B ratio_own, arm over stock (bgstab.py)", *bcells, f3(mean(list(bvals.values()))), "at most 1.10 on each seed", B)
    sw = lambda s: (lambda m: "-" if isinstance(m, str) or m.get("swim_stock") is None else f"{m.get('swim_arm_own')} / {m.get('swim_stock')}, masks overlap {m.get('mask_iou')}")(meas("bg", s, "arm"))  # noqa: E731
    T("B beside: swim px a frame, arm (own mask) / stock", *(sw(s) for s in SEEDS), "", "shown", "")

    # ---- P
    p_state, p_words = {}, []
    for line, rows, bar in P_LINES:
        seed_st = {s: [] for s in SEEDS}
        for title, measure, field, nd, kind, x in rows:
            cells, av, sv = [], [], []
            for s in SEEDS:
                a, d = val(measure, field, s, "arm"), val(measure, field, s, "stock")
                if isinstance(a, str) or isinstance(d, str):
                    cells.append("not measured")
                    seed_st[s].append(None)
                    notes.append(f"P {line}, {title.split(' (')[0]}, seed {s}: {a if isinstance(a, str) else d}")
                    continue
                good = ok(kind, x, a, d)
                seed_st[s].append(good)
                av.append(a)
                sv.append(d)
                extra = f" ({a / d:.3f}x)" if kind == "ratio" and d else f" ({a - d:+.{nd}f})"
                cells.append(f"{a:.{nd}f} / {d:.{nd}f}{extra}" + ("" if good else "*"))
            T(f"P{line[0]} {title}, arm / stock", *cells, "-" if not av else f"{mean(av):.{nd}f} / {mean(sv):.{nd}f}", bar, "")
        st = {s: (False if False in v else None if None in v else True) for s, v in seed_st.items()}  # a seed misses a line on any row
        nmiss, nopen = sum(v is False for v in st.values()), sum(v is None for v in st.values())
        p_state[line] = MISSED if nmiss >= 2 else HELD if nmiss + nopen <= 1 else NOTM
        word = {True: "holds", False: "misses", None: "not measured"}
        T(f"**P{line[0]} {line[2:]}**", *(word[st[s]] for s in SEEDS), "", "a miss on 2 or 3 seeds is a miss", f"**{p_state[line]}**" + (f" ({nmiss} seed misses)" if nmiss == 1 and p_state[line] == HELD else ""))
        p_words.append((line, p_state[line], nmiss))
    P = MISSED if MISSED in p_state.values() else HELD if all(v == HELD for v in p_state.values()) else NOTM

    # ---- first pass (decides nothing)
    fp = lambda f, nd: [(lambda v: "-" if isinstance(v, str) else f"{v:.{nd}f}")(val("steps", f, s, "arm")) for s in SEEDS]  # noqa: E731
    T("first pass: luma PSNR dB against stock, mean of frames", *fp("psnr_vs_S_mean", 2), "", "decides nothing", "")
    T("first pass: PCC of frames against stock", *fp("pcc_vs_S", 4), "", "decides nothing", "")

    # ---- V
    vb, vb_n = {}, 0
    for s in SEEDS:
        for side in ("stock", "arm"):
            got = {}
            try:
                for ln in open(os.path.join(armdir, "vb", f"t1742k-{arm}-s{s}-{side}.log"), errors="replace"):
                    if ln.startswith("VB "):
                        got.update({k: v for k, v in json.loads(ln[3:]).items() if k != "tag"})
            except (FileNotFoundError, ValueError):
                pass
            vb[s, side] = got
            vb_n += all(isinstance(got.get(d), (int, float)) for d, _ in VB_DIMS)
    v_txt = []
    if vb_n == 2 * len(SEEDS):
        V = HELD
        for dim, allow in VB_DIMS:
            ma, ms = mean([vb[s, "arm"][dim] for s in SEEDS]), mean([vb[s, "stock"][dim] for s in SEEDS])
            good = round(ma - ms, 6) >= -allow
            V = V if good else MISSED
            T(f"V {dim}, arm / stock (fasth3-score)", *(f"{vb[s, 'arm'][dim]:.4f} / {vb[s, 'stock'][dim]:.4f}" for s in SEEDS),
              f"{ma:.4f} / {ms:.4f} ({ma - ms:+.4f})" + ("" if good else "*"), f"three-seed mean not more than {allow} under stock", "")  # fmt: skip
            v_txt.append(f"{dim.replace('_', ' ')} {ma - ms:+.4f}")
    else:
        V = PEND
        T("V imaging_quality, motion_smoothness (fasth3-score)", *(f"{sum(bool(vb[s, x]) for x in ('stock', 'arm'))} of 2 scored" for s in SEEDS), "", "three-seed mean: 0.004 / 0.001 under stock at most", "")
    T("**V VBENCH**", "", "", "", "", "", f"**{V}**" + (f" ({vb_n} of 6 clips have both scores)" if V == PEND else ""))

    # ---- A
    a_st, a_txt = {}, []
    for label, field, fmt in (("track length s", "track_s", "{:.3f}"), ("level, RMS dB full scale", "rms_db", "{:.1f}"), ("peak dB", "peak_db", "{:.1f}"),
                              ("samples at full scale (0.999 or over)", "clipped", "{:d}"), ("silent 50 ms windows %", "silent_windows_pct", "{:.1f}"),
                              ("last sound at s", "last_sound_s", "{:.2f}")):  # fmt: skip
        cells = []
        for s in SEEDS:
            a, d = meas("audio", s, "arm"), meas("audio", s, "stock")
            g = lambda m: "not measured" if isinstance(m, str) else "no track" if not m.get("has_track") else "-" if m.get(field) is None else fmt.format(m[field])  # noqa: E731
            cells.append(f"{g(a)} / {g(d)}")
        T(f"A {label}, arm / stock", *cells, "", "shown beside stock", "")
    for s in SEEDS:
        a, d = meas("audio", s, "arm"), meas("audio", s, "stock")
        if isinstance(a, str) or isinstance(d, str):
            a_st[s] = None
            notes.append(f"A seed {s}: {a if isinstance(a, str) else d}")
            continue
        bad = []
        if not a.get("has_track") or not a.get("samples"):
            bad.append("no sound track")
        else:
            ref = d.get("track_s") if d.get("has_track") else None
            if ref is not None and a["track_s"] < ref - 0.05:
                bad.append(f"cut: {a['track_s']:.2f} s against stock's {ref:.2f} s")
            if a.get("video_s") and a["track_s"] < a["video_s"] - 0.05:
                bad.append(f"cut: {a['track_s']:.2f} s of sound under {a['video_s']:.2f} s of picture")
            if a.get("rms_db") is None or a["rms_db"] < -60 or a.get("silent_windows_pct", 0) >= 50:
                bad.append(f"silent: RMS {a.get('rms_db')} dB, {a.get('silent_windows_pct')} % silent windows")
        a_st[s] = not bad
        if bad:
            a_txt.append(f"seed {s}: " + "; ".join(bad))
    A = MISSED if any(v is False for v in a_st.values()) else HELD if all(a_st.values()) else NOTM
    lv = [(meas("audio", s, "arm"), meas("audio", s, "stock")) for s in SEEDS]
    lv = [(a, d) for a, d in lv if not isinstance(a, str) and not isinstance(d, str) and a.get("rms_db") is not None and d.get("rms_db") is not None]
    lvl_txt = ""
    if lv:
        dl = mean([a["rms_db"] - d["rms_db"] for a, d in lv])
        lvl_txt = (f" Level: the arm is {abs(dl):.1f} dB {'louder' if dl > 0 else 'quieter'} than stock on the mean (no bar in the rule); samples at full scale: "
                   f"arm {sum(a.get('clipped', 0) for a, d in lv)}, stock {sum(d.get('clipped', 0) for a, d in lv)}.")  # fmt: skip
    aw = {True: "sound, whole", False: "silent or cut", None: "not measured"}
    T("**A AUDIO**", *(aw[a_st[s]] for s in SEEDS), "", "silent or cut is a miss; the level has no bar", f"**{A}**")

    # ---- the arm's seconds, split
    split = ["| clip | load | before the forwards | " + " | ".join(f"f{i}" for i in range(1, 7)) + " | after the last forward | audio stage | decode | rest | call s |",
             "|" + " --- |" * 14]  # fmt: skip
    hand = []
    for s in SEEDS:
        for side in ("stock", "arm"):
            r = rec[s, side]
            if r is None:
                continue
            try:
                m, st = r["marks"], r["step_t"]
                fw = [st[0] - m["denoising:start"]] + [b - a for a, b in zip(st, st[1:])]
                parts = [m["denoising:start"]] + fw + [m["denoising:end"] - st[-1], m["audio:end"] - m["audio:start"], m["vae:end"] - m["vae:start"]]
                rest = r["call_s"] - sum(parts)
                fcell = (fw + ["-"] * 6)[:6] if len(fw) <= 6 else fw[:5] + [sum(fw[5:])]
                tag = f"seed {s} {side if side == 'stock' else arm}" + (" (cold, no seconds row)" if cold[s] and (r.get("first_of_kind_in_process") or r.get("warm_up_clip")) else "")
                split.append(f"| {tag} | {r['host']['load1']:.1f} | {parts[0]:.3f} | " + " | ".join(x if isinstance(x, str) else f"{x:.3f}" for x in fcell)
                             + f" | {parts[-3]:.3f} | {parts[-2]:.3f} | {parts[-1]:.3f} | {rest:+.3f} | {r['call_s']:.3f} |")  # fmt: skip
                k = int(ARMS[arm][0])
                if side == "arm" and not cold[s] and len(fw) == 6 and k < 5:
                    hand.append((mean(fw[:k]), fw[k], mean(fw[k + 1:])))
            except Exception as e:
                split.append(f"| seed {s} {side} | split not readable from the record ({type(e).__name__}) |" + " |" * 12)
    hand_txt = ""
    if hand:
        lo, first_full, full = (mean([h[i] for h in hand]) for i in range(3))
        k = int(ARMS[arm][0])
        hand_txt = (f"Steady arm clips, mean: a small forward {lo:.3f} s, forward {k + 1} (the first full-size one, with the upscaler hand-off) "
                    f"{first_full:.3f} s, a later full-size forward {full:.3f} s, so the hand-off costs about {first_full - full:.3f} s.")  # fmt: skip

    # ---- verdict and note
    states = (("S", S), ("B", B), ("P", P), ("V", V), ("A", A))
    line_txt = ", ".join(f"{k} {v}" for k, v in states)
    missed = [k for k, v in states if v == MISSED]
    if twin is False:
        verdict = "NO ROW (the job's stock seed-44 clip is not its blx04 twin; the lines read " + line_txt + ")"
    elif form_bad:
        verdict = "NO ROW (the clips are not the arm the rule names: " + "; ".join(form_bad)[:200] + ")"
    elif missed:
        verdict = f"MISS ({', '.join(missed)} missed; {line_txt})"
    elif all(v == HELD for _, v in states) and twin:
        verdict = f"PASS ({line_txt})"
    else:
        verdict = f"not yet ({line_txt})"
    here = lambda p: os.path.join(armdir, p)  # noqa: E731

    def note(short):
        w = [f"Arm {arm} ({ARMS[arm][2]}) against the stock clips of its own job on {BOX}, tree {tree} on build {BUILD}"]
        w[0] += (f", 1-minute host load {min(loads):.1f} to {max(loads):.1f}" if loads else "") + ", no power limit named in the records."
        if saved is not None:
            gap = s_arm - TARGET
            w.append(f"A steady clip takes {s_arm:.2f} s against stock's {s_stock:.2f} s: {saved:.2f} s saved (seed{'s' * (len(steady) != 1)} {', '.join(map(str, steady))}"
                     + ("".join(f"; seed {s} is no seconds row: {cold[s]}" for s in SEEDS if cold[s]) if not short else "") + ").")  # fmt: skip
            w.append(f"Against the 8.0 s target {gap:.2f} s is left." if gap > 0 else f"That is {-gap:.2f} s under the 8.0 s target.")
        else:
            w.append("No steady pair of clips, so no seconds yet.")
        w.append(f"S {S}.")
        w.append(f"B {B}" + (" (ratio " + ", ".join(f"{bvals[s]:.2f}" for s in SEEDS if s in bvals) + f" on seed{'s' * (len(bvals) != 1)} " + ", ".join(str(s) for s in SEEDS if s in bvals) + "; bar 1.10)" if bvals else "") + ".")
        bad = [f"{ln[2:].lower()}" + (f" on {n} seeds" if not short else "") for ln, stt, n in p_words if stt == MISSED]
        openp = [ln[2:].lower() for ln, stt, n in p_words if stt == NOTM]
        w.append(f"P {P}" + (" (missed: " + ", ".join(bad) + ")" if bad else "") + (" (not measured: " + ", ".join(openp) + ")" if openp else "") + ".")
        w.append(f"V {V}" + (" (" + ", ".join(v_txt) + " against stock)" if v_txt else " (not scored yet; the list is " + here("vb.list") + ")" if not short else "") + ".")
        w.append(f"A {A}" + (" (" + "; ".join(a_txt) + ")" if a_txt and not short else "") + ".")
        if missing:
            w.append(f"{len(missing)} of 6 clips are missing.")
        if twin is not True:
            w.append("The stock seed-44 twin check " + ("failed." if twin is False else "is not done."))
        w.append(f"Verdict: {verdict.split(' (')[0]}.")
        return "NOTE " + " ".join(w)

    nt = note(False)
    if len(nt) >= 900:
        nt = note(True)
    if len(nt) >= 900:
        nt = nt[:890].rsplit(" ", 1)[0] + " ..."

    out.append(f"# t1742 arm {arm} against the stock clips of its own job")
    out.append("")
    out.append(f"Written {time.strftime('%Y-%m-%d %H:%M PST')} by tt-project/t1742/rows1742.sh {arm} (model-free; rule: tt-project/t1713/RULE.txt, lines S B P V A and the addendum of 00:25 PST 12-13 (arm H1)).")
    out.append("")
    out.append(f"- Arm {arm}: {ARMS[arm][2]}. Record: lowres {' at '.join(str(x) for x in ((next((rec[s, 'arm'] for s in SEEDS if rec[s, 'arm']), None) or {}).get('lowres') or ['not there']))}, job {some.get('job')}, " + ("form as the rule names it." if not form_bad else "FORM DIFFERS: " + "; ".join(form_bad)))
    out.append(f"- Box {BOX}" + ("" if on_box else " (not confirmed by the record's paths)") + f", tree {tree} on build {BUILD} (the build is the addendum's; the records carry the tree only). "
               "Power limit: none named in the records. Stock and arm come from one process, pair by pair, from the same noise.")  # fmt: skip
    out.append(f"- Clips: {clips}. " + ("All 6 clips and records are there." if not missing else f"MISSING ({len(missing)} of 6): " + "; ".join(missing) + "."))
    out.append(f"- Twin check, stock seed 44: {twin_txt}.")
    out.append("- Same start noise, stock and arm: " + ", ".join(f"seed {s} " + ("clip missing" if noise[s] is None else "yes" if noise[s] else "NO") for s in SEEDS) + ".")
    out.append("- Read from the job's own mp4 exports (one exporter, same settings for stock and arm; the lossless frames stay on the box). "
               "Tools and windows are those of tasks 1616 / 1700 (qual1700.sh); the chat-run tools get the start picture they were always run with "
               "(chat-run/chili/ex4-first.jpg), steps1429.py gets data/t1444/frames/ex4-first.png and ex4-last.png and the mp4's decoded frames.")  # fmt: skip
    out.append("- In a cell: arm / stock, then the ratio or the difference; `*` = this seed breaks the bar.")
    out.append("")
    out.append("## Per seed")
    out.append("")
    out += tab
    out.append("")
    out.append("## Seconds of each clip, split (from marks and step_t of the records)")
    out.append("")
    out += split
    if hand_txt:
        out += ["", hand_txt]
    out.append("")
    out.append("## Lines")
    out.append("")
    s_why = f"{saved:.3f} s a clip saved on {len(steady)} steady seed(s) {steady}, bar 0.15 s; arm {s_arm:.3f} s, stock {s_stock:.3f} s, {s_arm - TARGET:+.3f} s against the 8.0 s target" if saved is not None else "no steady pair"
    cold_txt = "".join(f" Seed {s} is no seconds row ({cold[s]}); its pictures count." for s in SEEDS if cold[s] and rec[s, "stock"] and rec[s, "arm"])
    out.append(f"- S SECONDS: {S}. {s_why}.{cold_txt}")
    out.append(f"- B BACKGROUND: {B}. ratio_own " + (", ".join(f"seed {s} {bvals[s]:.3f}" for s in SEEDS if s in bvals) or "on no seed") + "; bar 1.10 on each seed.")
    out.append(f"- P PICTURE: {P}. " + "; ".join(f"{ln} {stt}" + (f" ({n} seed{'s' * (n != 1)} miss)" if n else "") for ln, stt, n in p_words) + ".")
    out.append(f"- V VBENCH: {V}. " + ("three-seed mean against stock: " + ", ".join(v_txt) + "." if v_txt else f"{vb_n} of 6 clips scored. Score with `tt-project/harness/bin/fasth3-score --list {here('vb.list')}`, then run this script again."))
    out.append(f"- A AUDIO: {A}. " + ("; ".join(a_txt) if a_txt else "every measured arm track is whole and has sound" if any(a_st.values()) else "no track measured") + ". Silent = RMS under -60 dB full scale or half the 50 ms windows silent; cut = over 0.05 s shorter than stock's track or than the picture." + lvl_txt)
    if notes:
        out.append("")
        out.append("## Not measured, with the reason")
        out.append("")
        seen = []
        for n in notes:
            if n not in seen:
                seen.append(n)
                out.append(f"- {n}")
    out.append("")
    out.append(f"Files: cache {here('measures.jsonl')}, tool logs {here('log')}, background masks {here('bgviz')}, scoring list {here('vb.list')}, scoring logs {here('vb')}.")
    out.append("")
    out.append(f"VERDICT {arm}: {verdict}")
    out.append(nt)
    text = "\n".join(out) + "\n"
    dst = os.path.join(armdir, f"ROWS-{arm}.md")
    with open(dst + ".tmp", "w") as f:
        f.write(text)
    os.replace(dst + ".tmp", dst)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "put":
        sys.exit(put(*sys.argv[2:6]))
    if len(sys.argv) == 5 and sys.argv[1] == "judge":
        sys.exit(judge(*sys.argv[2:5]))
    sys.exit(__doc__)

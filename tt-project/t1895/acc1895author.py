#!/usr/bin/env python3
"""acc1895author.py: the author-relative rows of FastH3 task 1895 (Flash arm A first + last), by ltx-rt-mac's
a-fl-acceptance-protocol.md (SHA256 0a99173556d1aaadb5c52e922055ef440481952ba053b8b3d8d30d2cda7492a5, gate 2 and
its PCC/PSNR paragraph) and the author gate of RULE-v2.json (sha256 924524bf...6cd6). The tool the addendum
RULE-v2-author pins. No model, no device, no scoring. Run with python -I (numpy, PyAV), beside acc1895v2.py.

Clips. D = the dense twin, A = the arm, R = the authors' fp32 CPU render of the same case from the same start
noise. Per frame f = 0..242 (all 243 frames, no window, no time warp, no registration, no histogram or exposure
change), X against Y on the full 1344x768 frame:
  rgb_psnr_db   10 log10(255^2 / MSE) over the 8-bit rgb24 values of the three channels
  luma_psnr_db  the same over luma Y = 0.2126 R + 0.7152 G + 0.0722 B (float32, 0-255 units; acc1895v2.py's luma)
  luma_pcc      centred Pearson correlation over the frame's luma pixels (float64 sums)
Zero MSE is exact equality: the frame's PSNR is stored as "exact" (no 99 dB) and counts as larger than any number.
A frame pair where either luma array is constant has no PCC: "equal-constant" if the arrays are equal, else
"undefined"; neither is a number, and the statistic of that pair is PENDING (inspection), never a made-up 1.
Stored per pair and representation: all 243 values, the mean, the minimum and its frame index.

Representations (the same decoder call for every stream: PyAV frame.to_ndarray(format="rgb24"), acc1895v2.py's
rgb_frames):
  lossless   D and A: the yuv420p planar frames the device job kept (.yuv). R: the 8-bit RGB PNG frames the
             authors' decode wrote (frames/NNNN.png, 243 files in name order). R's frames are RGB 4:4:4 and ours are
             yuv420p: our side carries one chroma subsampling, D and A alike. Nothing lossy on either side.
  delivered  D and A: the delivered mp4 of the device job (our export). R: the mp4 named on the command line; the
             addendum says which file that is and that it is not the same encode as ours if it is not. Each side
             is lossy here: labelled so in every row.
Gates (mode case, with the addendum's epsilons), per representation and per q in rgb_psnr_db, luma_psnr_db,
luma_pcc:   mean_f q(A,R) >= mean_f q(D,R) - eps[q][mean]   AND   min_f q(A,R) >= min_f q(D,R) - eps[q][min]
12 gates a case; one miss = MISS on the author lines; a missing or undefined value = PENDING. A-D is printed in
rows of its own and is no pass line. No verdict on the arm.

  acc1895author.py selftest
  acc1895author.py calib CASE D.yuv D.mp4 R_FRAMES_DIR R.mp4 OUT.json PAIR.json    D against R only (three runs a case)
  acc1895author.py eps OUT1.json OUT2.json OUT3.json EPS.json                      the case's margins and receipt
  acc1895author.py freeze EPS1.json ... EPS6.json RULE-v2-author.json              the addendum: all six controls
  acc1895author.py case CASE D.yuv A.yuv D.mp4 A.mp4 R_FRAMES_DIR R.mp4 OUT.json RULE-v2-author.json

Corrected successor of the tool pinned as f4ee56fa...9c60 (AUTHOR-TOOL-PIN.json), by ltx-rt-mac's preflight of
12-14 11:40 PST; made before any R existed, no statistic, gate, window or label changed, nothing clipped or
normalized:
  1. eps reads the stored "exact". Three runs that are all exact with identical summaries (mean, minimum, its
     frame, the count of exact frames) give the margin 0.0. Exact in one run and finite in another, exact runs with
     unlike summaries, or a run with no number (undefined PCC) give no margin: the word pending, and that gate is
     PENDING. A value that is no finite number in range, or a boolean, stops eps.
  2. Receipts. calib takes PAIR.json, the cohort's frozen pair record of the case (acc1895v2.py pair, rows-v2):
     the D files must be the bytes it names as dense, never the bytes it names as arm, and must decode to the
     bytes it records (a name without -d0 is not enough). Each calibration file carries a receipt: mode, case,
     tool and acc1895v2.py hashes, decoder, dependencies (python, numpy, PyAV, the libav libraries, machine),
     frame count and size, the cohort record, and per representation the source hash and the decoded rgb24 hash
     of D and of R. eps wants three files of mode calib, from three runs, whose receipts are equal and match
     their own rows. freeze wants one eps file per cohort case, all six, made by this file with this decoder and
     these dependencies. case wants that addendum whole, D and R files with the receipt's source hashes, the arm
     files the cohort record names, the same decoder and dependencies, and the same decoded bytes.
  3. case checks every control of the addendum before it opens A: a margin is a finite number >= 0 (never a
     boolean, Infinity or NaN) or the word pending, it must be the margin the three stored summaries give, and
     every stored statistic must be valid. A gate whose D-R value in the case run is not a value of its
     calibration is PENDING. An undefined PCC stays PENDING.
Margins are per case (its own D/R control), per statistic and per representation. No A-R figure exists before the
addendum holds three repeats on identical bytes of all six D/R controls.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time

import av
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2_SHA = "7388edfc5ce68aae8021fd94de2f54aa15854255bce512ff9ac71580c6e68be8"  # acc1895v2.py as RULE-v2.json pins it
_spec = importlib.util.spec_from_file_location("acc1895v2", os.path.join(HERE, "acc1895v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
W, H, FRAMES = v2.W, v2.H, v2.LAST + 1
QS = ("rgb_psnr_db", "luma_psnr_db", "luma_pcc")
REPS = ("lossless", "delivered")
STS = ("mean", "min")
ME = "tt-project/t1895/acc1895author.py"
RULE_V2_SHA = "924524bfee8ab1291048beb63015ce4e27da0a9839bed9ed701e4fcc21ee6cd6"  # RULE-v2.json
COHORT = ("ex4-s45", "ex4-s46", "ex2-s45", "ex2-s46", "ex5-s45", "ex5-s46")  # MANIFEST.json's six cases
CALIB_MODE = "calib: D against R only"
EPS_MODE = "eps: three repeats on the identical bytes of one D/R control"
BOUND = ("tool_sha256", "acc1895v2_sha256", "decoder", "dependencies", "frames", "size")


def png_frames(folder, info=None):
    """R's lossless frames: the folder's .png files in name order, each as (H, W, 3) uint8 rgb24 by PyAV."""
    names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
    h, fmts = hashlib.sha256(), set()
    for n in names:
        p = os.path.join(folder, n)
        h.update(f"{n} {v2.file_sha(p)}\n".encode())
        with av.open(p) as c:
            fr = next(c.decode(video=0))
        assert (fr.width, fr.height) == (W, H), f"{p}: {fr.width}x{fr.height}"
        fmts.add(fr.format.name)
        yield fr.to_ndarray(format="rgb24")
    if info is not None:
        info.update(path=folder, files=len(names), first=names[0] if names else None,
                    last=names[-1] if names else None, names_and_file_sha256_list_sha256=h.hexdigest(),
                    png_pix_fmt=sorted(fmts),
                    note="rgb24 PNG is read as stored; any other pix_fmt is converted by libswscale's default")


def frames_of(path, info):
    if os.path.isdir(path):
        return png_frames(path, info)
    info.update(path=path, file_sha256=v2.file_sha(path))
    return v2.rgb_frames(path, info)


def luma(rgb):
    f = rgb.astype(np.float32)
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def frame_q(x, y):
    """The three per-frame values of rgb24 frame x against rgb24 frame y; inf = zero MSE, a string = no PCC."""
    mse = float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2))
    lx, ly = luma(x).astype(np.float64), luma(y).astype(np.float64)
    lmse = float(np.mean((lx - ly) ** 2))
    a, b = lx - lx.mean(), ly - ly.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den == 0.0:
        pcc = "equal-constant" if np.array_equal(lx, ly) else "undefined"
    else:
        pcc = float((a * b).sum()) / den
    psnr = lambda m: math.inf if m == 0.0 else 10.0 * math.log10(255.0 ** 2 / m)
    return {"rgb_psnr_db": psnr(mse), "luma_psnr_db": psnr(lmse), "luma_pcc": pcc}


def summary(rows):
    """mean, minimum and its frame index per statistic over the frames; None where a frame has no number."""
    out = {}
    for q in QS:
        vals = [r[q] for r in rows]
        if any(isinstance(v, str) for v in vals):
            out[q] = {"mean": None, "min": None, "min_frame": None,
                      "no_number_frames": [i for i, v in enumerate(vals) if isinstance(v, str)]}
            continue
        exact = [i for i, v in enumerate(vals) if v == math.inf]
        out[q] = {"mean": math.inf if exact else float(np.mean(np.array(vals, np.float64))),
                  "min": min(vals), "min_frame": int(np.argmin(np.array(vals, np.float64))),
                  "exact_frames": len(exact)}
    return out


def plain(o):
    """JSON form: inf (zero MSE) is written as the string "exact"."""
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, float) and o == math.inf:
        return "exact"
    return o


def compare(streams, pairs, frames=FRAMES):
    """streams: {name: path}; pairs: [(x, y)]. One pass over all streams in step; rows per pair, info per stream."""
    info = {n: {} for n in streams}
    gens = {n: frames_of(p, info[n]) for n, p in streams.items()}
    hs = {n: hashlib.sha256() for n in streams}
    rows, t = {f"{x}-{y}": [] for x, y in pairs}, 0
    while True:
        cur = {n: next(g, None) for n, g in gens.items()}
        if all(v is None for v in cur.values()):
            break
        assert all(v is not None for v in cur.values()), f"frame {t}: a stream ended early: " + \
            ", ".join(n for n, v in cur.items() if v is None)
        for n, v in cur.items():
            hs[n].update(np.ascontiguousarray(v).tobytes())
        for x, y in pairs:
            rows[f"{x}-{y}"].append(frame_q(cur[x], cur[y]))
        t += 1
    assert t == frames, f"{t} frames, not {frames}"
    for n in streams:
        info[n].update(frames=t, rgb24_sha256=hs[n].hexdigest())
    return {"streams": info, "pairs": {k: {"summary": summary(r), "per_frame": {q: [x[q] for x in r] for q in QS}}
                                        for k, r in rows.items()}}


def deps():
    return {"python": platform.python_version(), "machine": platform.machine(), "numpy": np.__version__,
            "av": av.__version__, "libraries": {k: ".".join(map(str, v)) for k, v in sorted(av.library_versions.items())}}


def base(case, frames=FRAMES):
    me = os.path.abspath(__file__)
    got = v2.file_sha(os.path.join(HERE, "acc1895v2.py"))
    assert got == V2_SHA, f"acc1895v2.py is {got}, not the file RULE-v2.json pins"
    return {"case": case, "tool": ME, "tool_sha256": v2.file_sha(me),
            "acc1895v2_sha256": got, "decoder": v2.DECODER, "dependencies": deps(), "frames": frames,
            "size": f"{W}x{H}",
            "delivered_label": "lossy on each side: our export against the R mp4 the addendum names"}


def rid(o):
    """The sha256 of a record's canonical JSON."""
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_sha(path):
    """A source's identity without decoding: the file's sha256, or for R's frame folder the sha256 over its
    "name file-sha256" lines in name order (what png_frames records)."""
    if not os.path.isdir(path):
        return v2.file_sha(path)
    h = hashlib.sha256()
    for n in sorted(n for n in os.listdir(path) if n.endswith(".png")):
        h.update(f"{n} {v2.file_sha(os.path.join(path, n))}\n".encode())
    return h.hexdigest()


def cohort_record(case, pair_json):
    """Which bytes are the case's dense twin and which its arm: the cohort's frozen pair record (acc1895v2.py pair)."""
    p = json.load(open(pair_json))
    assert p.get("tool") == "acc1895v2.py pair" and p.get("case") == case, f"{pair_json}: not the pair record of {case}"
    rec = {"pair_record_sha256": v2.file_sha(pair_json), "pair_record_decoder": p.get("decoder")}
    for arm in ("dense", "arm"):
        rec[arm] = {rep: {k: p["clips"][f"{arm} {rep}"][k] for k in ("file_sha256", "rgb24_sha256")} for rep in REPS}
    for rep in REPS:
        for k in ("file_sha256", "rgb24_sha256"):
            d, a = rec["dense"][rep][k], rec["arm"][rep][k]
            assert isinstance(d, str) and isinstance(a, str) and len(d) == len(a) == 64 and d != a, \
                f"{pair_json}: {rep} {k} of dense and arm are not two different sha256"
    return rec


def receipt(res, coh):
    """What a calibration run read and with what: the bindings eps, freeze and case want equal."""
    rc = {k: res[k] for k in ("mode", "case") + BOUND}
    rc["cohort_record"], rc["inputs"] = coh, {}
    for rep in REPS:
        s = res["rows"][rep]["streams"]
        rc["inputs"][rep] = {n: {"source_sha256": s[n].get("file_sha256") or s[n]["names_and_file_sha256_list_sha256"],
                                 "rgb24_sha256": s[n]["rgb24_sha256"], "frames": s[n]["frames"]} for n in ("D", "R")}
    return rc


def stat_ok(q, v):
    """A stored statistic: None (no number), "exact" (PSNR only) or a finite number in range, never a boolean."""
    if v is None:
        return True
    if isinstance(v, str):
        return v == "exact" and q != "luma_pcc"
    if type(v) not in (int, float) or not math.isfinite(v):
        return False
    return -1.0 - 1e-9 <= v <= 1.0 + 1e-9 if q == "luma_pcc" else v >= 0.0


def cell_ok(q, c, frames):
    """A stored D-R summary cell is a valid calibration statistic."""
    if not isinstance(c, dict) or not (stat_ok(q, c.get("mean")) and stat_ok(q, c.get("min"))):
        return False
    if c.get("mean") is None or c.get("min") is None:
        return c.get("mean") is None and c.get("min") is None and bool(c.get("no_number_frames"))
    n, f = c.get("exact_frames"), c.get("min_frame")
    if type(n) is not int or type(f) is not int or not (0 <= n <= frames and 0 <= f < frames):
        return False
    if (c["mean"] == "exact") != (n > 0) or (c["min"] == "exact") != (n == frames):
        return False
    return c["mean"] == "exact" or c["min"] <= c["mean"] + 1e-9


def margin_ok(m):
    """A margin is a finite number >= 0 (never a boolean) or the word pending."""
    if isinstance(m, str):
        return m == "pending"
    return type(m) in (int, float) and math.isfinite(m) and m >= 0


def margin_of(q, st, cells, frames=FRAMES):
    """The repeatability margin of one statistic from the D-R summary cells of the three runs: (margin, None) or
    ("pending", why). Zero MSE is the stored word exact, never a number of dB."""
    assert len(cells) == 3 and all(cell_ok(q, c, frames) for c in cells), \
        f"{q}: an invalid calibration statistic: {json.dumps(cells)[:400]}"
    vals = [c[st] for c in cells]
    if any(v is None for v in vals):
        return "pending", "a run has no number (undefined PCC)"
    ex = [v == "exact" for v in vals]
    if all(ex):
        if all(c == cells[0] for c in cells):
            return 0.0, None
        return "pending", "exact in every run, but the runs' summaries differ"
    if any(ex):
        return "pending", "exact in one run and finite in another"
    return max(vals) - min(vals), None


def margins(sums, frames=FRAMES):
    """sums: per run {representation: {statistic: cell}}. The margin table and the list of pending entries."""
    assert isinstance(sums, list) and len(sums) == 3, "no three calibration summaries"
    table, pend = {}, []
    for q in QS:
        table[q] = {}
        for st in STS:
            table[q][st] = {}
            for rep in REPS:
                m, why = margin_of(q, st, [s[rep][q] for s in sums], frames)
                table[q][st][rep] = m
                if why:
                    pend.append(f"{q}.{st}.{rep}: {why}")
    return table, pend


def check_control(case, rec, cur):
    """One frozen D/R control of the addendum is whole, valid and of this tool, decoder and dependencies. Raises
    before any clip is read; cur is base() of the running tool."""
    assert isinstance(rec, dict) and rec.get("case") == case and rec.get("mode") == EPS_MODE and rec.get("runs") == 3, \
        f"{case}: no three-repeat D/R control"
    rc = rec.get("receipt")
    assert isinstance(rc, dict) and rid(rc) == rec.get("receipt_sha256") and rc.get("mode") == CALIB_MODE \
        and rc.get("case") == case, f"{case}: the control's receipt is not a D-R calibration of this case"
    for k in BOUND:
        assert rc.get(k) == cur[k], f"{case}: {k} of the calibration is not this run's: {rc.get(k)!r}"
    e = rec.get("epsilon")
    for q in QS:
        for st in STS:
            for rep in REPS:
                try:
                    m = e[q][st][rep]
                except (KeyError, TypeError):
                    raise AssertionError(f"{case} {q}.{st}.{rep}: no margin") from None
                assert margin_ok(m), f"{case} {q}.{st}.{rep}: margin {m!r} is not a finite number >= 0 or pending"
    table, _ = margins(rec.get("summaries"), cur["frames"])
    assert table == e, f"{case}: the margins are not the ones the three calibration summaries give"
    return rec


def gate(dv, av_, ep, cal):
    """One author gate. dv, av_: this run's D-R and A-R statistic (inf = exact, None = no number); ep: the frozen
    margin or pending; cal: the three calibration values of D-R as stored."""
    if dv is None or av_ is None:
        return {"result": "PENDING", "why": "a frame has no number"}
    if isinstance(ep, str):
        return {"result": "PENDING", "why": "no margin: the calibration runs gave no common number",
                "dense_vs_R": dv, "arm_vs_R": av_}
    pv = plain(dv)
    if all(c == "exact" for c in cal):
        held = pv == "exact"
    else:
        held = pv != "exact" and min(cal) <= pv <= max(cal)
    if not held:
        return {"result": "PENDING", "why": "D-R of this run is not a value of its calibration", "dense_vs_R": dv,
                "arm_vs_R": av_, "calibration": cal}
    ok = bool(av_ >= dv - ep)
    return {"dense_vs_R": dv, "arm_vs_R": av_, "epsilon": ep, "result": "pass" if ok else "MISS",
            "arm_minus_dense": None if math.inf in (dv, av_) else av_ - dv}


def show(case, rep, name, s):
    for q in QS:
        c = s[q]
        if c["mean"] is None:
            print(f"{case} {rep} {name} {q}: no number at frames {c['no_number_frames'][:8]}: PENDING (inspection)")
        else:
            f = lambda v: "exact" if v == math.inf else f"{v:.6f}"
            print(f"{case} {rep} {name} {q}: mean {f(c['mean'])} min {f(c['min'])} at frame {c['min_frame']}")


def finish(res, out):
    with open(out, "w") as f:
        json.dump(plain(res), f, indent=1)
    print(f"written {out}")


def calib(case, d_yuv, d_mp4, r_dir, r_mp4, out, pair_json, frames=FRAMES):
    assert not os.path.exists(out), f"{out} exists: a calibration run is never written over"
    for p in (d_yuv, d_mp4):
        assert "-d0" not in os.path.basename(p), f"{p}: an arm clip; calib reads D against R only"
    coh = cohort_record(case, pair_json)
    for rep, p in (("lossless", d_yuv), ("delivered", d_mp4)):
        got = v2.file_sha(p)
        assert got != coh["arm"][rep]["file_sha256"], f"{p}: the arm's bytes; calib reads D against R only"
        assert got == coh["dense"][rep]["file_sha256"], f"{p}: not the dense clip the cohort's pair record names"
    res = base(case, frames)
    res["mode"] = CALIB_MODE
    res["run"] = {"started_ns": time.time_ns(), "pid": os.getpid(), "host": platform.node()}
    res["rows"] = {}
    for rep, d, r in (("lossless", d_yuv, r_dir), ("delivered", d_mp4, r_mp4)):
        res["rows"][rep] = compare({"D": d, "R": r}, [("D", "R")], frames)
    res["receipt"] = receipt(res, coh)
    for rep in REPS:
        assert res["receipt"]["inputs"][rep]["D"]["rgb24_sha256"] == coh["dense"][rep]["rgb24_sha256"], \
            f"{rep}: D decodes to other bytes than the cohort's pair record holds (another decoder or dependency)"
    res["receipt_sha256"] = rid(res["receipt"])
    for rep in REPS:
        show(case, rep, "D-R", res["rows"][rep]["pairs"]["D-R"]["summary"])
    finish(res, out)


def eps_record(outs):
    """The margins of one D/R control from its three calibration files, with the receipt they share."""
    assert len(outs) == 3 and len({os.path.realpath(o) for o in outs}) == 3, "eps wants three calibration files"
    runs = [json.load(open(o)) for o in outs]
    me = v2.file_sha(os.path.abspath(__file__))
    for o, r in zip(outs, runs):
        assert r.get("mode") == CALIB_MODE, f"{o}: mode {r.get('mode')!r}, not a D-R calibration run"
        for rep in REPS:
            assert sorted(r["rows"][rep]["streams"]) == ["D", "R"] and list(r["rows"][rep]["pairs"]) == ["D-R"], \
                f"{o}: {rep} holds other streams than D and R"
        rc = r.get("receipt")
        assert isinstance(rc, dict) and rc == receipt(r, rc.get("cohort_record")) and rid(rc) == r.get("receipt_sha256"), \
            f"{o}: the receipt is not of this file's rows"
        assert rc["tool_sha256"] == me, f"{o}: made by another version of this tool"
        for rep in REPS:
            assert rc["inputs"][rep]["D"]["source_sha256"] == rc["cohort_record"]["dense"][rep]["file_sha256"] \
                and rc["inputs"][rep]["D"]["rgb24_sha256"] == rc["cohort_record"]["dense"][rep]["rgb24_sha256"], \
                f"{o}: {rep} D is not the dense clip of the cohort's pair record"
        assert isinstance(r.get("run"), dict) and "started_ns" in r["run"], f"{o}: no run stamp"
    r0 = runs[0]["receipt"]
    for o, r in zip(outs[1:], runs[1:]):
        diff = sorted(k for k in set(r0) | set(r["receipt"]) if r0.get(k) != r["receipt"].get(k))
        assert not diff, f"{o}: not the same bytes, decoder or dependencies as {outs[0]}: {diff} differ"
    assert len({json.dumps(r["run"], sort_keys=True) for r in runs}) == 3, "the three files are not three runs"
    sums = [{rep: r["rows"][rep]["pairs"]["D-R"]["summary"] for rep in REPS} for r in runs]
    table, pend = margins(sums, r0["frames"])
    same = all(r["rows"][rep]["pairs"] == runs[0]["rows"][rep]["pairs"] for r in runs for rep in REPS)
    return {"case": r0["case"], "mode": EPS_MODE, "runs": 3, "all_values_identical": same, "tool_sha256": me,
            "receipt": r0, "receipt_sha256": rid(r0), "calibration_files_sha256": [v2.file_sha(o) for o in outs],
            "run_stamps": [r["run"] for r in runs], "summaries": sums, "epsilon": table, "pending": pend}


def eps(o1, o2, o3, out):
    assert not os.path.exists(out), f"{out} exists: a calibration record is never written over"
    rec = eps_record([o1, o2, o3])
    print(json.dumps({k: rec[k] for k in ("case", "runs", "all_values_identical", "tool_sha256", "receipt_sha256",
                                          "epsilon", "pending")}, indent=1))
    finish(rec, out)


def freeze(eps_outs, out, cohort=COHORT, frames=FRAMES):
    """The addendum RULE-v2-author: the three-repeat D/R control of every cohort case, or nothing."""
    assert not os.path.exists(out), f"{out} exists: an addendum is never written over"
    cur = base("freeze", frames)
    recs = [json.load(open(o)) for o in eps_outs]
    assert sorted(str(r.get("case")) for r in recs) == sorted(cohort), \
        f"the controls are not the cohort's cases, each once: {[r.get('case') for r in recs]}"
    ctl = {r["case"]: check_control(r["case"], r, cur) for r in recs}
    finish({"task": 1895, "what": "RULE-v2-author: the author addendum of RULE-v2.json for Flash arm A first + last",
            "rule_v2_sha256": RULE_V2_SHA, "tools": {ME: cur["tool_sha256"],
                                                      "tt-project/t1895/acc1895v2.py": cur["acc1895v2_sha256"]},
            "decoder": cur["decoder"], "dependencies": cur["dependencies"], "cohort": list(cohort),
            "margins": "per case (its own D/R control), statistic and representation: the largest absolute "
                       "difference among three runs on identical bytes; pending where the runs gave no common number",
            "labels": {"lossless": "D and A yuv420p frames against R's 8-bit RGB PNG frames: our side carries one "
                                   "chroma subsampling, a representation difference, not normalized",
                       "delivered": "lossy on each side, unequal encoders: our export against R's own mp4; "
                                    "includes full-pipeline error, not normalized"},
            "eps_files_sha256": {r["case"]: v2.file_sha(o) for r, o in zip(recs, eps_outs)},
            "controls": ctl}, out)


def case_rows(case, d_yuv, a_yuv, d_mp4, a_mp4, r_dir, r_mp4, out, rule, cohort=COHORT, frames=FRAMES):
    assert not os.path.exists(out), f"{out} exists: a case record is never written over"
    rule_d = json.load(open(rule))
    res = base(case, frames)
    assert rule_d.get("tools", {}).get(ME) == res["tool_sha256"], \
        "the addendum does not name this file's sha256: no A-R figure before the tool is pinned and calibrated"
    ctl = rule_d.get("controls")
    assert isinstance(ctl, dict) and sorted(ctl) == sorted(cohort) and case in ctl, \
        "the addendum does not hold the three-repeat D/R control of every cohort case: no A-R figure before then"
    for c in cohort:  # every margin and calibration statistic, before any clip is opened
        check_control(c, ctl[c], res)
    mine = ctl[case]
    rc, e, coh = mine["receipt"], mine["epsilon"], mine["receipt"]["cohort_record"]
    for rep, d, r in (("lossless", d_yuv, r_dir), ("delivered", d_mp4, r_mp4)):  # D and R first, A after them
        for n, p in (("D", d), ("R", r)):
            assert source_sha(p) == rc["inputs"][rep][n]["source_sha256"], \
                f"{p}: not the {n} bytes of the {rep} calibration of {case}"
    for rep, a in (("lossless", a_yuv), ("delivered", a_mp4)):
        assert v2.file_sha(a) == coh["arm"][rep]["file_sha256"], f"{a}: not the arm clip the cohort's pair record names"
    res.update(mode="case", rule=rule, rule_sha256=v2.file_sha(rule), control_receipt_sha256=mine["receipt_sha256"],
               rows={}, gates={})
    miss = pending = False
    for rep, d, a, r in (("lossless", d_yuv, a_yuv, r_dir), ("delivered", d_mp4, a_mp4, r_mp4)):
        got = compare({"D": d, "A": a, "R": r}, [("D", "R"), ("A", "R"), ("A", "D")], frames)
        for n in ("D", "R"):
            assert got["streams"][n]["rgb24_sha256"] == rc["inputs"][rep][n]["rgb24_sha256"], \
                f"{rep} {n}: decodes to other bytes than in its calibration"
        assert got["streams"]["A"]["rgb24_sha256"] == coh["arm"][rep]["rgb24_sha256"], \
            f"{rep} A: decodes to other bytes than the cohort's pair record holds"
        res["rows"][rep], res["gates"][rep] = got, {}
        for name in ("D-R", "A-R", "A-D"):
            show(case, rep, name + (" (no pass line)" if name == "A-D" else ""), got["pairs"][name]["summary"])
        sd, sa = got["pairs"]["D-R"]["summary"], got["pairs"]["A-R"]["summary"]
        for q in QS:
            for st in STS:
                g = gate(sd[q][st], sa[q][st], e[q][st][rep], [s[rep][q][st] for s in mine["summaries"]])
                miss, pending = miss or g["result"] == "MISS", pending or g["result"] == "PENDING"
                res["gates"][rep][f"{q}.{st}"] = g
                print(f"{case} {rep} gate {q} {st}: " + json.dumps(plain(g)))
    res["case_author"] = "MISS" if miss else ("PENDING" if pending else "pass")
    print(f"{case}: {res['case_author']} on the author lines (PSNR and PCC against R, mean and minimum, both "
          "representations) by RULE-v2 and its author addendum; no verdict on the arm")
    finish(res, out)


def _enc(path, frames, codec, opts=None):
    """Selftest only: rgb24 frames into one PNG file or a small mp4."""
    with av.open(path, "w") as c:
        st = c.add_stream("png") if codec == "png" else c.add_stream(codec, rate=24)
        st.width, st.height, st.pix_fmt = W, H, "rgb24" if codec == "png" else "yuv420p"
        if opts:
            st.options = opts
        for f in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


def _refused(what, fn, *a, **k):
    """Selftest only: fn must stop with an AssertionError that says `what`; any other error ends the selftest."""
    try:
        fn(*a, **k)
    except AssertionError as err:
        assert what in str(err), f"refused for another reason than {what!r}: {err}"
    else:
        raise SystemExit(f"selftest: not refused: {what}")


def selftest_fixes(rng):
    """One test per preflight fix of 12-14: exact margins, receipts, and margin checks before A is opened."""
    # fix 1, margins from stored summaries: exact, mixtures, no number, finite, invalid
    E = {"mean": "exact", "min": "exact", "min_frame": 0, "exact_frames": 3}
    F = lambda mean, mn=39.0: {"mean": mean, "min": mn, "min_frame": 1, "exact_frames": 0}
    P = {"mean": "exact", "min": 41.5, "min_frame": 2, "exact_frames": 1}  # one exact frame: extended PSNR mean
    NO = {"mean": None, "min": None, "min_frame": None, "no_number_frames": [1]}
    for st in STS:
        assert margin_of("rgb_psnr_db", st, [E, E, E], 3) == (0.0, None)
        assert margin_of("luma_psnr_db", st, [E, F(40.0), F(40.0)], 3)[0] == "pending"
        assert margin_of("luma_pcc", st, [NO, NO, NO], 3)[0] == "pending"
    assert margin_of("rgb_psnr_db", "mean", [F(40.0), F(40.5), F(40.25)], 3) == (0.5, None)
    assert margin_of("rgb_psnr_db", "min", [F(40.0, 39.0), F(40.0, 38.75), F(40.0, 39.0)], 3) == (0.25, None)
    assert margin_of("rgb_psnr_db", "mean", [P, P, P], 3) == (0.0, None) and margin_of("rgb_psnr_db", "min", [P, P, P], 3) == (0.0, None)
    assert margin_of("rgb_psnr_db", "mean", [P, P, dict(P, exact_frames=2)], 3)[0] == "pending"
    for badv in (math.nan, math.inf, -1.0, True, "99", "exact "):
        _refused("an invalid calibration statistic", margin_of, "rgb_psnr_db", "mean", [F(40.0), F(40.0), F(badv)], 3)
    _refused("an invalid calibration statistic", margin_of, "luma_pcc", "mean", [E, E, E], 3)  # no exact PCC
    _refused("an invalid calibration statistic", margin_of, "luma_pcc", "min", [F(0.5, 1.5)] * 3, 3)
    assert [margin_ok(m) for m in (0.0, 0.25, 3, "pending")] == [True] * 4
    assert not any(margin_ok(m) for m in (math.inf, math.nan, -0.1, True, False, "0", "exact", None, [0.0]))
    # the gate: no number and no margin are PENDING, never a pass
    assert gate(None, 1.0, 0.0, [None] * 3)["result"] == "PENDING" and gate(0.9, None, 0.0, [0.9] * 3)["result"] == "PENDING"
    assert gate(40.0, 39.0, "pending", ["exact", 40.0, 40.0])["result"] == "PENDING"
    assert gate(40.0, 39.95, 0.1, [39.95, 40.0, 40.05])["result"] == "pass"
    assert gate(40.0, 39.8, 0.1, [39.95, 40.0, 40.05])["result"] == "MISS"
    assert gate(41.0, 41.0, 0.1, [39.95, 40.0, 40.05])["result"] == "PENDING"  # D-R moved off its calibration
    assert gate(math.inf, math.inf, 0.0, ["exact"] * 3)["result"] == "pass"
    assert gate(math.inf, 50.0, 0.0, ["exact"] * 3)["result"] == "MISS"
    assert gate(50.0, 50.0, 0.0, ["exact"] * 3)["result"] == "PENDING"
    # fixes 2 and 3 on files: a cohort of two cases x and y, three frames each
    with tempfile.TemporaryDirectory() as d:
        j = lambda *p: os.path.join(d, *p)

        def dump(o, name):
            with open(j(name), "w") as f:
                json.dump(o, f)
            return j(name)

        def rgb_sha(p):
            h = hashlib.sha256()
            for g in v2.rgb_frames(p):
                h.update(np.ascontiguousarray(g).tobytes())
            return h.hexdigest()

        coh, x264 = ("x", "y"), {"preset": "ultrafast", "crf": "20"}
        for c in coh:
            for arm in ("d5", "d0"):
                rng.integers(16, 236, (3, H * 3 // 2, W), dtype=np.uint8).tofile(j(f"{c}-{arm}.yuv"))
                _enc(j(f"{c}-{arm}.mp4"), v2.rgb_frames(j(f"{c}-{arm}.yuv")), "libx264", x264)
            rgb = list(v2.rgb_frames(j(f"{c}-d5.yuv")))
            if c == "y":  # y's R is two levels off its D: finite numbers on the lossless side too
                rgb = [np.clip(g.astype(np.int16) + 2, 0, 255).astype(np.uint8) for g in rgb]
            os.mkdir(j(f"{c}-R"))
            for t, g in enumerate(rgb):
                _enc(j(f"{c}-R", f"{t:04d}.png"), [g], "png")
            _enc(j(f"{c}-R.mp4"), rgb, "libx264", x264)
            dump({"tool": "acc1895v2.py pair", "case": c, "decoder": v2.DECODER, "clips": {
                f"{n} {rep}": {"file_sha256": v2.file_sha(j(f"{c}-{arm}{ext}")), "rgb24_sha256": rgb_sha(j(f"{c}-{arm}{ext}"))}
                for n, arm in (("dense", "d5"), ("arm", "d0")) for rep, ext in (("lossless", ".yuv"), ("delivered", ".mp4"))}},
                 f"{c}-pair.json")
            for i in range(3):
                calib(c, j(f"{c}-d5.yuv"), j(f"{c}-d5.mp4"), j(f"{c}-R"), j(f"{c}-R.mp4"), j(f"{c}-cal{i}.json"),
                      j(f"{c}-pair.json"), frames=3)
            eps(*[j(f"{c}-cal{i}.json") for i in range(3)], j(f"{c}-eps.json"))
        ex, ey = (json.load(open(j(f"{c}-eps.json"))) for c in coh)
        # fix 1 on files: x's lossless side is exact in all three runs; the stored word gives the margin 0.0
        assert ex["summaries"][2]["lossless"]["rgb_psnr_db"] == E and ex["summaries"][2]["lossless"]["luma_psnr_db"] == E
        assert all(ex["epsilon"][q][st]["lossless"] == 0.0 for q in QS for st in STS) and not ex["pending"]
        assert all(type(e["epsilon"][q][st][rep]) is float and e["epsilon"][q][st][rep] == 0.0
                   for e in (ex, ey) for q in QS for st in STS for rep in REPS) and ex["all_values_identical"]
        assert type(ey["summaries"][0]["lossless"]["rgb_psnr_db"]["mean"]) is float \
            and type(ey["summaries"][0]["delivered"]["rgb_psnr_db"]["min"]) is float
        # fix 2: calib takes only the bytes the cohort's pair record names as dense, under any name
        cx = (j("x-d5.mp4"), j("x-R"), j("x-R.mp4"), j("no.json"), j("x-pair.json"))
        _refused("an arm clip", calib, "x", j("x-d0.yuv"), *cx, frames=3)
        shutil.copy(j("x-d0.yuv"), j("z-d5.yuv"))
        _refused("the arm's bytes", calib, "x", j("z-d5.yuv"), *cx, frames=3)
        _refused("not the dense clip", calib, "x", j("y-d5.yuv"), *cx, frames=3)
        _refused("not the pair record of x", calib, "x", j("x-d5.yuv"), *cx[:4], j("y-pair.json"), frames=3)
        # fix 2: eps takes three D-R calibration runs with equal receipts that match their own rows
        cal = [j(f"x-cal{i}.json") for i in range(3)]
        run3 = json.load(open(cal[2]))

        def third(edit, resign=True):
            q = json.loads(json.dumps(run3))
            edit(q)
            if resign:
                q["receipt"] = receipt(q, q["receipt"]["cohort_record"])
                q["receipt_sha256"] = rid(q["receipt"])
            return [cal[0], cal[1], dump(q, "third.json")]

        _refused("not a D-R calibration run", eps_record, third(lambda q: q.update(mode="case"), False))
        _refused("['decoder'] differ", eps_record, third(lambda q: q.update(decoder="another decoder")))
        _refused("['dependencies'] differ", eps_record, third(lambda q: q["dependencies"].update(numpy="0")))
        _refused("['inputs'] differ", eps_record,
                 third(lambda q: q["rows"]["delivered"]["streams"]["R"].update(rgb24_sha256="0" * 64)))
        _refused("['inputs'] differ", eps_record,
                 third(lambda q: q["rows"]["lossless"]["streams"]["R"].update(names_and_file_sha256_list_sha256="0" * 64)))
        _refused("is not the dense clip of the cohort's pair record", eps_record,
                 third(lambda q: q["rows"]["lossless"]["streams"]["D"].update(rgb24_sha256="0" * 64)))
        _refused("the receipt is not of this file's rows", eps_record,
                 third(lambda q: q["rows"]["lossless"]["streams"]["D"].update(file_sha256="0" * 64), False))
        _refused("made by another version of this tool", eps_record, third(lambda q: q.update(tool_sha256="0" * 64)))
        _refused("other streams than D and R", eps_record,
                 third(lambda q: q["rows"]["lossless"]["pairs"].update({"A-R": {}}), False))
        _refused("three calibration files", eps_record, [cal[0], cal[0], cal[1]])
        _refused("not three runs", eps_record, [cal[0], cal[1], third(lambda q: q.update(run=json.load(open(cal[0]))["run"]))[2]])
        _refused("never written over", eps, *cal, j("x-eps.json"))
        # the freeze: every cohort case or nothing
        _refused("not the cohort's cases", freeze, [j("x-eps.json")], j("rule0.json"), cohort=coh, frames=3)
        _refused("not the cohort's cases", freeze, [j("x-eps.json"), j("x-eps.json")], j("rule0.json"), cohort=coh, frames=3)
        freeze([j("x-eps.json"), j("y-eps.json")], j("rule.json"), cohort=coh, frames=3)
        rule, me = json.load(open(j("rule.json"))), v2.file_sha(os.path.abspath(__file__))
        assert rule["tools"][ME] == me and sorted(rule["controls"]) == ["x", "y"] and not os.path.exists(j("rule0.json"))
        # fix 3: every control is checked before A is opened. The A paths below do not exist: opening one would
        # end the selftest with FileNotFoundError instead of the refusal.
        nowhere = j("no-such-arm-clip")
        args = lambda c, a=None, dy=None: (c, dy or j(f"{c}-d5.yuv"), a or j(f"{c}-d0.yuv"), j(f"{c}-d5.mp4"),
                                           a or j(f"{c}-d0.mp4"), j(f"{c}-R"), j(f"{c}-R.mp4"), j("no.json"))

        def bad(edit):
            q = json.loads(json.dumps(rule))
            edit(q)
            return dump(q, "bad.json")

        k = dict(cohort=coh, frames=3)
        for m in (math.inf, math.nan, -0.1, True, False, "0", None):  # in the other case's control: all six count
            p = bad(lambda q: q["controls"]["y"]["epsilon"]["rgb_psnr_db"]["mean"].update(delivered=m))
            _refused("is not a finite number >= 0 or pending", case_rows, *args("x", nowhere), p, **k)
        for m in (5.0, "pending"):
            p = bad(lambda q: q["controls"]["x"]["epsilon"]["luma_pcc"]["min"].update(lossless=m))
            _refused("not the ones the three calibration summaries give", case_rows, *args("x", nowhere), p, **k)
        for badv in (math.nan, math.inf, True):
            p = bad(lambda q: q["controls"]["x"]["summaries"][0]["delivered"]["luma_psnr_db"].update(mean=badv))
            _refused("an invalid calibration statistic", case_rows, *args("x", nowhere), p, **k)
        _refused("of every cohort case", case_rows, *args("x", nowhere), bad(lambda q: q["controls"].pop("y")), **k)
        _refused("no three-repeat D/R control", case_rows, *args("x", nowhere),
                 bad(lambda q: q["controls"]["y"].update(runs=1)), **k)
        _refused("the control's receipt is not", case_rows, *args("x", nowhere),
                 bad(lambda q: q["controls"]["y"]["receipt"].update(decoder="another decoder")), **k)

        def other_decoder(q):  # a control calibrated with another decoder, its receipt hash made to fit
            c = q["controls"]["y"]
            c["receipt"]["decoder"] = "another decoder"
            c["receipt_sha256"] = rid(c["receipt"])

        _refused("decoder of the calibration is not this run's", case_rows, *args("x", nowhere), bad(other_decoder), **k)
        _refused("does not name this file's sha256", case_rows, *args("x", nowhere),
                 bad(lambda q: q["tools"].update({ME: "0" * 64})), **k)
        _refused("not the D bytes of the lossless calibration", case_rows, *args("x", nowhere, j("y-d5.yuv")), j("rule.json"), **k)
        _refused("not the arm clip the cohort's pair record names", case_rows, *args("x", j("y-d5.yuv")), j("rule.json"), **k)
        assert not os.path.exists(j("no.json"))
        # a whole case run: x's D is R exactly on the lossless side, its arm is other noise: MISS, no verdict
        a = args("x")
        case_rows(*a[:7], j("x-case.json"), j("rule.json"), **k)
        got = json.load(open(j("x-case.json")))
        g = got["gates"]["lossless"]["rgb_psnr_db.mean"]
        assert got["case_author"] == "MISS" and g["dense_vs_R"] == "exact" and g["result"] == "MISS" \
            and g["epsilon"] == 0.0 and g["arm_minus_dense"] is None and type(g["arm_vs_R"]) is float, g
        assert got["control_receipt_sha256"] == ex["receipt_sha256"] and "A-D" in got["rows"]["delivered"]["pairs"]


def selftest():
    rng = np.random.default_rng(1895)
    x = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    q = frame_q(x, x)
    assert q["rgb_psnr_db"] == math.inf and q["luma_psnr_db"] == math.inf and abs(q["luma_pcc"] - 1.0) < 1e-12, q
    y = np.clip(x.astype(np.int16), 2, 253).astype(np.uint8)
    z = y + 2  # a +2 offset on every channel: MSE 4 on rgb and on luma (weights sum to 1), PCC 1
    q = frame_q(z, y)
    want = 10 * math.log10(255.0 ** 2 / 4.0)
    assert abs(q["rgb_psnr_db"] - want) < 1e-9 and abs(q["luma_psnr_db"] - want) < 1e-3, (q, want)
    assert abs(q["luma_pcc"] - 1.0) < 1e-6, q
    c1, c2 = np.full((H, W, 3), 7, np.uint8), np.full((H, W, 3), 9, np.uint8)
    assert frame_q(c1, c1)["luma_pcc"] == "equal-constant" and frame_q(c1, c2)["luma_pcc"] == "undefined"
    assert frame_q(c1, x)["luma_pcc"] == "undefined"
    inv = 255 - x
    assert abs(frame_q(inv, x)["luma_pcc"] + 1.0) < 1e-6
    s = summary([frame_q(z, y), frame_q(x, x), frame_q(c1, c2)])
    assert s["luma_pcc"]["mean"] is None and s["luma_pcc"]["no_number_frames"] == [2]
    assert s["rgb_psnr_db"]["mean"] == math.inf and s["rgb_psnr_db"]["exact_frames"] == 1 \
        and s["rgb_psnr_db"]["min_frame"] == 0 and abs(s["rgb_psnr_db"]["min"] - want) < 1e-9, s
    s = summary([frame_q(z, y), frame_q(inv, x)])
    assert s["luma_pcc"]["min_frame"] == 1 and abs(s["luma_pcc"]["mean"]) < 1e-6 and s["rgb_psnr_db"]["min_frame"] == 1, s
    assert plain({"a": [math.inf, 1.5]}) == {"a": ["exact", 1.5]}
    with contextlib.redirect_stdout(io.StringIO()):
        selftest_fixes(rng)
    print(f"selftest ok (exact margins, receipts, margins checked before A): {v2.DECODER}; acc1895v2.py {V2_SHA[:12]}")


if __name__ == "__main__":
    cmd, n = (sys.argv[1] if len(sys.argv) > 1 else ""), len(sys.argv)
    if cmd == "selftest" and n == 2:
        selftest()
    elif cmd == "calib" and n == 9:
        calib(*sys.argv[2:])
    elif cmd == "eps" and n == 6:
        eps(*sys.argv[2:])
    elif cmd == "freeze" and n == 3 + len(COHORT):
        freeze(sys.argv[2:-1], sys.argv[-1])
    elif cmd == "case" and n == 11:
        case_rows(*sys.argv[2:])
    else:
        sys.exit(__doc__)

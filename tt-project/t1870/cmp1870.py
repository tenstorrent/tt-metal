# t1870: the device's forwards 1 and 2 of the Flash first + last + voice job (the dump the device job of task 1870
# writes in drive1841.py's format, seed 42) against the CONSTRUCTED CPU reference (ref1870.py's forwardNN.pt: x, xa,
# timestep, r, v, va, seconds). The CPU side is not a run of the authors' release: their code has no first + last
# picture with a voice, see CPU-REF-PLAN.md. "authors" in the keys below means "the constructed CPU reference".
# From tt-project/t1841/cmp1841.py; added: cosine and relative L2 lines per forward, the two pictures apart.
# torch (CPU) and numpy only.
#   <venv>/bin/python -I cmp1870.py --dev <device dump folder> --ref <folder with forwardNN.pt> --out <json>
# Rows on both sides: [condition | target]; video condition = the two anchored pictures (first, then last: 1008 rows
# each at 1344x768), audio condition = the reference voice. The device's fNN-v / fNN-va hold target rows only (its forward makes no condition velocity); the authors'
# v / va hold all rows. No sign or scale change between the sides: timestep = 1 - sigma, next x = x + (r - t) * v.
# For every forward on both sides: PCC and relative RMS (rms(device - authors) / rms(authors)) of the inputs (picture
# reference, video, reference voice, audio rows) and of the velocities (video and audio target rows), the time
# levels, and the target rows after the step. Also the device's start rows against the authors' forward 1 input.
# "forward N" in the text counts from 1; the files count from 00.
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--dev", required=True, help="the device dump folder (start-*.npy, fNN-*.npy, meta.json)")
p.add_argument("--ref", required=True, help="the constructed CPU reference's folder with forwardNN.pt")
p.add_argument("--out", required=True, help="the json to write")
a = p.parse_args()
DEV, REF, OUT = Path(a.dev), Path(a.ref), Path(a.out)
ERRORS, LINES = [], []
TOL = 1e-6  # time levels: float32 on one side, float64 on the other


def say(text):
    LINES.append(text)
    print(text, flush=True)


def stats(dev, ref):
    """PCC, cosine, relative RMS and the largest gap of two row blocks of the same shape (device, authors)."""
    if dev is None or ref is None:
        return None
    if dev.shape != ref.shape:
        return {"error": f"shapes differ: device {list(dev.shape)}, authors {list(ref.shape)}"}
    if dev.size == 0:
        return None
    x, y = dev.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    out = {"rows": int(dev.shape[0]), "finite": bool(np.isfinite(x).all() and np.isfinite(y).all())}
    if not out["finite"]:
        out["error"] = "not finite"
        return out
    dx, dy = x - x.mean(), y - y.mean()
    den = math.sqrt(float(dx @ dx) * float(dy @ dy))
    norm = math.sqrt(float(x @ x) * float(y @ y))
    rms_ref = math.sqrt(float(y @ y) / y.size)
    diff = x - y
    out.update(
        pcc=float(dx @ dy) / den if den > 0 else None,
        cos=float(x @ y) / norm if norm > 0 else None,
        rel_rms=math.sqrt(float(diff @ diff) / diff.size) / rms_ref if rms_ref > 0 else None,
        max_abs=float(np.abs(diff).max()),
        rms_dev=math.sqrt(float(x @ x) / x.size),
        rms_ref=rms_ref,
    )
    return out


def rows2d(t):
    """A saved tensor of the authors' side as rows x channels."""
    t = torch.as_tensor(t).detach().float()
    return np.ascontiguousarray(t.reshape(-1, t.shape[-1]).numpy())


def load_npy(name):
    f = DEV / name
    if not f.exists():
        return None
    arr = np.load(f, allow_pickle=False)
    return arr.reshape(-1, arr.shape[-1])


def load_pt(n):
    f = REF / f"forward{n:02d}.pt"
    if not f.exists():
        return None
    return torch.load(f, map_location="cpu", weights_only=True)


def head(rows, count):
    return None if rows is None or count <= 0 or rows.shape[0] < count else rows[:count]


def tail(rows, count):
    return None if rows is None or count <= 0 or rows.shape[0] < count else rows[rows.shape[0] - count:]


def split(rows, cond, target, what):
    """(condition rows, target rows) of a [condition | target] block; a block of target rows only gives (None, rows)."""
    if rows is None:
        return None, None
    if rows.shape[0] == cond + target:
        return head(rows, cond), tail(rows, target)
    if rows.shape[0] == target:
        return None, rows
    ERRORS.append(f"{what}: {rows.shape[0]} rows, neither {cond} + {target} nor {target}")
    return None, tail(rows, target)


def pcc(s):
    if not s or s.get("pcc") is None:
        return "n/a"
    return f"{s['pcc']:.6f}"


def rel(s):
    if not s or s.get("rel_rms") is None:
        return "n/a"
    return f"{s['rel_rms']:.4f}"


def cos(s):
    if not s or s.get("cos") is None:
        return "n/a"
    return f"{s['cos']:.6f}"


def halves(dev, ref, count):
    """The condition rows of the first and of the last picture apart (equal halves, first picture first)."""
    if dev is None or ref is None or count <= 0 or count % 2:
        return None, None
    k = count // 2
    return stats(dev[:k], ref[:k]), stats(dev[k:], ref[k:])


def pairs_of(t, r):
    """Sorted, distinct (timestep, r) pairs."""
    out = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in zip(t, r)})
    return [list(v) for v in out]


def level_gap(dev_pairs, ref_pairs):
    """Largest distance from a pair of one side to its nearest pair of the other side."""
    if not dev_pairs or not ref_pairs:
        return None

    def far(xs, ys):
        return max(min(max(abs(x[0] - y[0]), abs(x[1] - y[1])) for y in ys) for x in xs)

    return max(far(dev_pairs, ref_pairs), far(ref_pairs, dev_pairs))


def main():
    res = {"dev": str(DEV), "ref": str(REF), "torch": torch.__version__, "numpy": np.__version__,
           "ref_is": "constructed CPU reference (ref1870.py), not a run of the authors' release"}
    try:
        res["ref_layout"] = json.loads((REF / "layout.json").read_text())
    except Exception:  # noqa: BLE001
        ERRORS.append("the reference folder has no layout.json: was it made by ref1870.py with the two anchors?")
    meta = {}
    try:
        meta = json.loads((DEV / "meta.json").read_text())
    except Exception as e:  # noqa: BLE001
        ERRORS.append(f"meta.json: {type(e).__name__}: {e}"[:300])
    res["dev_done"] = (DEV / "DONE").exists()
    res["dev_errors"] = meta.get("errors")
    den = (meta.get("denoise") or [{}])[0]

    # row counts: from meta.json, else from the files (the velocity file holds the target rows)
    rows = meta.get("rows") or {}
    cv, tv = (rows.get("video") or {}).get("condition"), (rows.get("video") or {}).get("target")
    ca, ta = (rows.get("audio") or {}).get("condition"), (rows.get("audio") or {}).get("target")
    if None in (cv, tv, ca, ta):
        x0, v0, xa0, va0 = (load_npy(f"f00-{k}.npy") for k in ("x", "v", "xa", "va"))
        if any(t is None for t in (x0, v0, xa0, va0)):
            ERRORS.append("no row counts: meta.json has none and the forward 1 files are not all there")
            return res
        tv, ta = v0.shape[0], va0.shape[0]
        cv, ca = x0.shape[0] - tv, xa0.shape[0] - ta
        res["counts_from"] = "the files of forward 1"
    cv, tv, ca, ta = int(cv), int(tv), int(ca), int(ta)
    res["rows"] = {"video": {"condition": cv, "target": tv}, "audio": {"condition": ca, "target": ta}}
    say(f"rows: video {cv} picture-ref + {tv} target, audio {ca} voice-ref + {ta} target; device dump "
        f"{'DONE' if res['dev_done'] else 'NOT DONE'}")

    dev_n = sorted(int(m.group(1)) for f in DEV.glob("f*-x.npy") for m in [re.fullmatch(r"f(\d\d)-x\.npy", f.name)] if m)
    ref_n = sorted(int(m.group(1)) for f in REF.glob("forward*.pt") for m in [re.fullmatch(r"forward(\d\d)\.pt", f.name)] if m)
    both = [n for n in dev_n if n in ref_n]
    res["forwards_device"], res["forwards_authors"], res["forwards_compared"] = dev_n, ref_n, both
    say(f"forwards (files from 00): device {dev_n}, authors {ref_n}, compared {both}")
    coef_v, coef_a = den.get("video_step_coefficient") or [], den.get("audio_step_coefficient") or []
    levels = den.get("levels") or []
    res["levels_seen_in_calls"] = den.get("levels_seen_in_calls")
    last = (meta.get("forwards") or (max(dev_n) + 1 if dev_n else 0)) - 1

    # the device's start rows against the authors' input of forward 1
    ref0 = load_pt(0)
    if ref0 is not None:
        try:
            rx, rxa = rows2d(ref0["x"]), rows2d(ref0["xa"])
            res["authors_rows"] = {"x": list(rx.shape), "xa": list(rxa.shape)}
            if rx.shape[0] != cv + tv or rxa.shape[0] != ca + ta:
                ERRORS.append(f"authors' forward 1 holds {rx.shape[0]} video and {rxa.shape[0]} audio rows; the device "
                              f"{cv} + {tv} and {ca} + {ta}")
            sv, sa = load_npy("start-video.npy"), load_npy("start-audio.npy")
            svc, svt = split(sv, cv, tv, "start-video.npy")
            sac, sat = split(sa, ca, ta, "start-audio.npy")
            res["start"] = {
                "video": stats(svt, tail(rx, tv)), "picture-ref": stats(svc, head(rx, cv)),
                "audio": stats(sat, tail(rxa, ta)), "voice-ref": stats(sac, head(rxa, ca)),
            }
            s = res["start"]
            s["first-picture"], s["last-picture"] = halves(svc, head(rx, cv), cv)
            say(f"START rows, the two pictures apart: first cos {cos(s['first-picture'])} rel L2 {rel(s['first-picture'])} | "
                f"last cos {cos(s['last-picture'])} rel L2 {rel(s['last-picture'])}")
            say(f"START rows (device host rows vs authors' forward 1 input): video {pcc(s['video'])} | picture-ref "
                f"{pcc(s['picture-ref'])} | audio {pcc(s['audio'])} | voice-ref {pcc(s['voice-ref'])}  (rel rms "
                f"{rel(s['video'])} | {rel(s['picture-ref'])} | {rel(s['audio'])} | {rel(s['voice-ref'])})")
        except Exception as e:  # noqa: BLE001
            ERRORS.append(f"start rows: {type(e).__name__}: {e}"[:300])
    else:
        ERRORS.append("the authors' forward00.pt is not there: no start compare")

    res["forwards"] = []
    for n in both:
        one = {"forward": n + 1, "file": f"{n:02d}"}
        res["forwards"].append(one)
        try:
            ref = ref0 if n == 0 else load_pt(n)
            rx, rxa, rv, rva = (rows2d(ref[k]) for k in ("x", "xa", "v", "va"))
            rxc, rxt = split(rx, cv, tv, f"authors' x of forward {n + 1}")
            rac, rat = split(rxa, ca, ta, f"authors' xa of forward {n + 1}")
            rvc, rvt = split(rv, cv, tv, f"authors' v of forward {n + 1}")
            rwc, rwt = split(rva, ca, ta, f"authors' va of forward {n + 1}")
            dxc, dxt = split(load_npy(f"f{n:02d}-x.npy"), cv, tv, f"f{n:02d}-x.npy")
            dac, dat = split(load_npy(f"f{n:02d}-xa.npy"), ca, ta, f"f{n:02d}-xa.npy")
            dvc, dvt = split(load_npy(f"f{n:02d}-v.npy"), cv, tv, f"f{n:02d}-v.npy")
            dwc, dwt = split(load_npy(f"f{n:02d}-va.npy"), ca, ta, f"f{n:02d}-va.npy")
            one["inputs"] = {"x video": stats(dxt, rxt), "x picture-ref": stats(dxc, rxc),
                             "xa audio": stats(dat, rat), "xa voice-ref": stats(dac, rac)}
            one["outputs"] = {"v video": stats(dvt, rvt), "va audio": stats(dwt, rwt),
                              "v picture-ref": stats(dvc, rvc) if dvc is not None else "the device has no condition velocity",
                              "va voice-ref": stats(dwc, rwc) if dwc is not None else "the device has no condition velocity"}
            # the authors' own condition velocity, for the record (how large it is against the target's)
            one["authors_condition_velocity_rms"] = {
                "picture-ref": None if rvc is None else float(np.sqrt(np.mean(rvc.astype(np.float64) ** 2))),
                "voice-ref": None if rwc is None else float(np.sqrt(np.mean(rwc.astype(np.float64) ** 2)))}
            fs = den.get("forward_s") or []
            one["seconds"] = {"device": fs[n] if n < len(fs) else None, "authors": ref.get("seconds")}

            # time levels: the device's (timestep, r) of each slot against the authors' pairs
            tl = {}
            try:
                rt = None if ref.get("timestep") is None else [float(v) for v in ref["timestep"].flatten()]
                rr = None if ref.get("r") is None else [float(v) for v in ref["r"].flatten()]
                tl["authors"] = {"timestep": rt, "r": rr}
                lv = levels[n] if n < len(levels) else None
                tl["device"] = lv
                if lv and rt is not None:
                    dev_pairs = pairs_of([v[0] for v in lv.values()], [v[1] for v in lv.values()])
                    if rr is not None and len(rr) == len(rt):
                        ref_pairs = pairs_of(rt, rr)
                        gap = level_gap(dev_pairs, ref_pairs)
                    else:  # no r on the authors' side (or another shape): the timesteps alone
                        ref_pairs = pairs_of(rt, rt)
                        gap = level_gap(pairs_of([q[0] for q in dev_pairs], [q[0] for q in dev_pairs]), ref_pairs)
                        tl["note"] = "the authors' r is not one value per timestep: timesteps compared alone"
                    tl.update(device_pairs=dev_pairs, authors_pairs=ref_pairs, max_gap=gap,
                              equal=bool(gap is not None and gap <= TOL))
                else:
                    tl["equal"] = None
                    tl["note"] = "no levels on one side"
            except Exception as e:  # noqa: BLE001
                tl["error"] = f"{type(e).__name__}: {e}"[:300]
            one["timestep"] = tl

            # after the step (target rows): authors' x + c * v against the device's next input (or its final rows)
            try:
                after = {}
                for key, c_list, r_x, r_v, nxt, fin, cond, target in (
                        ("video", coef_v, rxt, rvt, f"f{n + 1:02d}-x.npy", "final-video.npy", cv, tv),
                        ("audio", coef_a, rat, rwt, f"f{n + 1:02d}-xa.npy", "final-audio.npy", ca, ta)):
                    if n >= len(c_list) or r_x is None or r_v is None:
                        continue
                    name = nxt if (DEV / nxt).exists() else (fin if n == last else None)
                    if name is None:
                        continue
                    d_next = split(load_npy(name), cond, target, name)[1]
                    ref_next = r_x.astype(np.float64) + float(c_list[n]) * r_v.astype(np.float64)
                    after[key] = dict(stats(d_next, ref_next) or {}, device_file=name, step_coefficient=float(c_list[n]))
                one["after_step"] = after
            except Exception as e:  # noqa: BLE001
                one["after_step"] = {"error": f"{type(e).__name__}: {e}"[:300]}

            i, o, t = one["inputs"], one["outputs"], one["timestep"]
            head_ = ("ROWS flash first+last+voice vs constructed reference, forward" if n == 0
                     else "rows flash first+last+voice vs constructed reference, forward")
            say(f"{head_} {n + 1}: x video {pcc(i['x video'])} | x picture-ref {pcc(i['x picture-ref'])} | "
                f"xa audio {pcc(i['xa audio'])} | xa voice-ref {pcc(i['xa voice-ref'])} | "
                f"v video {pcc(o['v video'])} | va audio {pcc(o['va audio'])}")
            af = one.get("after_step") or {}
            say(f"  forward {n + 1} rel rms: x video {rel(i['x video'])} | x picture-ref {rel(i['x picture-ref'])} | "
                f"xa audio {rel(i['xa audio'])} | xa voice-ref {rel(i['xa voice-ref'])} | v video {rel(o['v video'])} | "
                f"va audio {rel(o['va audio'])}; after the step: video {pcc(af.get('video'))} | audio {pcc(af.get('audio'))}; "
                f"time levels equal: {t.get('equal')} (largest gap {'%.1e' % t['max_gap'] if isinstance(t.get('max_gap'), float) else t.get('max_gap')})")
            # task 1870's two numbers per forward: cosine and relative L2 (|device - reference| / |reference|, which
            # is the rel rms above) of the velocity and of the input, target rows only
            say(f"  COS/L2 forward {n + 1}: v video cos {cos(o['v video'])} rel L2 {rel(o['v video'])} | va audio cos "
                f"{cos(o['va audio'])} rel L2 {rel(o['va audio'])} | x video cos {cos(i['x video'])} rel L2 "
                f"{rel(i['x video'])} | xa audio cos {cos(i['xa audio'])} rel L2 {rel(i['xa audio'])}")
            del ref, rx, rxa, rv, rva
        except Exception as e:  # noqa: BLE001
            one["error"] = f"{type(e).__name__}: {e}"[:300]
            ERRORS.append(f"forward {n + 1}: {one['error']}")
    if 0 not in both:
        say("ROWS flash first+last+voice vs constructed reference, forward 1: not on both sides")
    res["not_compared"] = "the authors' final-latents.pt / final-audio-latents.pt are in the decode's layout, not rows"
    return res


res = {}
try:
    res = main() or {}
except Exception as e:  # noqa: BLE001
    ERRORS.append(f"{type(e).__name__}: {e}"[:300])
res["errors"] = ERRORS
res["lines"] = LINES
OUT.parent.mkdir(parents=True, exist_ok=True)
tmp = OUT.with_name(OUT.name + ".tmp")
tmp.write_text(json.dumps(res, indent=1, default=str) + "\n")
os.replace(tmp, OUT)
for e in ERRORS:
    print(f"ERROR {e}", flush=True)
print(f"wrote {OUT}", flush=True)
sys.exit(1 if ERRORS else 0)

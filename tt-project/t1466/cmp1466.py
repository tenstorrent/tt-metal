#!/usr/bin/env python
"""cmp1466.py [<label> ...]: the per-forward rows of task #1466 (CPU only, numpy; run through harness/bin/fasth3-cpu).

For each label (full: our matmul speed defaults off; srv: serving's load) and each request of the job (free: the
free-running run; fed: every forward handed the authors' input) it reads what drive_t1466.py saved per forward under
/home/smarton/fasth3/data/t1466/out/<label>/ and sets our clean estimate x0 (the step hook's input + sigma x the
model's output) against the authors' pN-x0-N-video.npy of task 1342's reference run (ComfyUI code, fp32, blx04's
CPU, hedgehog ex4, seed 44, 22 frames, 1344x768): PCC by latent frame 0-6 over the head window and over the whole
frame, with the PCC of that forward's input against the authors' x-in. Then the lines of Addendum 12 of
/home/smarton/fasth3/private/head-dip/RULE.txt, applied as written. PCC rows locate a difference; the picture
verdict stays the head-dip measure D with its crops.

Writes forwards1466.txt and forwards1466.json beside this file. Row mapping: stagecmp1462.py's (tested by
rowmap1466.py against the twin's saved pass-1 rows).
"""
import json
import sys
from pathlib import Path

import numpy as np

REF = Path("/home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card")
OUT = Path("/home/smarton/fasth3/data/t1466/out")
HERE = Path(__file__).resolve().parent
HEAD = (240, 328, 224, 208)  # x, y, w, h of the head window in the 1344x768 picture (R1 of RULE.txt)
FORWARDS = [(1, i) for i in range(8)] + [(2, i) for i in range(3)]
IN_LINE, I_LINE, I_GAP, II_LINE, FREE_LINE = 0.9999, 0.980, 0.010, 0.980, 0.960  # Addendum 12


def unrows(rows, C, F, H, W):
    """Device rows (frame-major tokens of C x 2 x 2) to C, F, H, W."""
    return rows.reshape(F, H // 2, W // 2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(C, F, H, W)


def audio_rows(x):
    """The authors' sound latent (1, C, 2, T) to our channel-major rows (2 x T, C)."""
    return x[0].transpose(1, 2, 0).reshape(-1, x.shape[1])


def pcc(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def head(W):
    x, y, w, h = (v * (W * 16 / 1344) / 16 for v in HEAD)
    return slice(int(y), int(np.ceil(y + h))), slice(int(x), int(np.ceil(x + w)))


def clip(rows, like):
    """Our rows (the clip is the last F x H/2 x W/2 of them) as C, F, H, W of the authors' array `like` (1, C, F, H, W)."""
    C, F, H, W = like.shape[1:]
    rows = np.asarray(rows, np.float64).reshape(-1, rows.shape[-1])
    return unrows(rows[-F * (H // 2) * (W // 2):], C, F, H, W)


def by_frame(ours, ref):
    """(head-window PCC, whole-frame PCC) per latent frame of two C, F, H, W arrays."""
    ys, xs = head(ref.shape[-1])
    return ([round(pcc(ours[:, f, ys, xs], ref[:, f, ys, xs]), 4) for f in range(ref.shape[1])],
            [round(pcc(ours[:, f], ref[:, f]), 4) for f in range(ref.shape[1])])


def load(name):
    return np.load(REF / name, allow_pickle=False).astype(np.float64)


def request(label, mode):
    name = f"{label}-{mode}"
    d = OUT / label
    if not (d / f"{name}.json").exists():
        return None
    rec = json.loads((d / f"{name}.json").read_text())
    sig = {(e["pass"], e["i"], e["stream"]): e for e in rec.get("lcm", [])}
    ref_sig = {1: load("p1-sigmas.npy"), 2: load("p2-sigmas.npy")}
    out = {"name": name, "label": label, "mode": mode, "job": rec.get("job"), "warnings": rec.get("warnings"),
           "render_s": rec.get("render_s"), "fed_handoff": rec.get("fed_handoff"), "forwards": []}
    for p, i in FORWARDS:
        row = {"fwd": f"p{p}.{i}", "pass": p, "i": i}
        f_x0, f_in = d / f"{name}.x0.p{p}.{i}.video.npy", d / f"{name}.xin.p{p}.{i}.video.npy"
        if not f_x0.exists():
            row["missing"] = f_x0.name
            out["forwards"].append(row)
            continue
        ref_x0, ref_in = load(f"p{p}-x0-{i}-video.npy"), load(f"p{p}-x-in-{i}-video.npy")
        row["head"], row["whole"] = by_frame(clip(np.load(f_x0), ref_x0), ref_x0[0])
        ours_in = clip(np.load(f_in), ref_in)
        ys, xs = head(ref_in.shape[-1])
        row["in_pcc"] = round(pcc(ours_in, ref_in[0]), 7)
        row["in_max_abs_diff"] = round(float(np.abs(ours_in - ref_in[0]).max()), 5)
        row["in_head_lf1"] = round(pcc(ours_in[:, 1, ys, xs], ref_in[0][:, 1, ys, xs]), 6)
        e = sig.get((p, i, "audio"))
        f_a0, f_ain = d / f"{name}.x0.p{p}.{i}.audio.npy", d / f"{name}.xin.p{p}.{i}.audio.npy"
        if e and f_a0.exists():
            sa, sv = float(e["sigma6"]), float(ref_sig[p][i])
            row["snd_sigma"] = [sa, round(sv, 6)]
            row["snd_in_pcc"] = round(pcc(np.load(f_ain), audio_rows(load(f"p{p}-x-in-{i}-audio.npy")) * (sa / sv)), 7)
            row["snd_x0_pcc"] = round(pcc(np.load(f_a0), audio_rows(load(f"p{p}-x0-{i}-audio.npy")) / 4.0), 4)
        row["counts"] = bool(row["in_pcc"] >= IN_LINE and row.get("snd_in_pcc", 0.0) >= IN_LINE)
        row["lf1"], row["low26"] = row["head"][1], min(row["head"][2:7])
        row["line_i"] = bool(row["lf1"] < I_LINE and row["lf1"] <= row["low26"] - I_GAP)
        out["forwards"].append(row)
    stages = {}
    for ext, ref_name in (("kf1", "p1-keyframe0-latent.npy"), ("kf", "p2-keyframe0-latent.npy"), ("p1", "p1-latent-video.npy"),
                          ("up", "p2-up-video.npy"), ("lat", "p2-latent-video.npy")):
        f = d / f"{name}.{ext}.npy"
        if f.exists():
            ref = load(ref_name)
            try:
                h, w = by_frame(clip(np.load(f), ref), ref[0])
                stages[ext] = {"against": ref_name, "head": h, "whole": w}
            except Exception as err:  # a shape this script does not know: say so, never guess
                stages[ext] = {"against": ref_name, "unread": f"{type(err).__name__}: {err}"[:160], "shape": list(np.load(f).shape)}
    out["stages"] = stages
    return out


def verdict(free, fed):
    """Addendum 12's lines, as written. Returns (letter or None, sentence)."""
    if fed is None or free is None:
        return None, "no verdict: " + ("the fed request" if fed is None else "the free-running request") + " was not kept"
    rows = [r for r in fed["forwards"] if "head" in r]
    if len(rows) < len(FORWARDS):
        return None, f"no verdict: {len(FORWARDS) - len(rows)} fed forwards were not saved"
    out_of_count = [r["fwd"] for r in rows if not r["counts"]]
    hit = next((r for r in rows if r["counts"] and r["line_i"]), None)
    if hit:
        return "i", (f"verdict (i): on the same input our model forward differs from the authors' in the head window of latent frame 1; "
                     f"first at forward {hit['fwd']} (latent frame 1 {hit['lf1']:.4f}, lowest of latent frames 2-6 {hit['low26']:.4f}; "
                     f"the lines are under {I_LINE} and at least {I_GAP} under frames 2-6)"
                     + (f"; fed forwards that do not count (input PCC under {IN_LINE}): {', '.join(out_of_count)}" if out_of_count else ""))
    if out_of_count:
        return None, f"no verdict, as measured: fed forwards whose input PCC is under {IN_LINE}: {', '.join(out_of_count)}"
    low = [f"{r['fwd']} {r['lf1']:.4f}" for r in rows if r["lf1"] < II_LINE]
    last = next((r for r in free["forwards"] if r["fwd"] == "p1.7" and "head" in r), None)
    if low:
        return None, f"no verdict, as measured: fed forwards under {II_LINE} at latent frame 1 without the gap to frames 2-6: {', '.join(low)}"
    if last is None:
        return None, "no verdict: the free-running request did not save pass 1's last forward"
    if last["lf1"] >= FREE_LINE:
        return None, (f"no verdict, as measured: every fed forward keeps latent frame 1 at {II_LINE} or more, but the free-running run does "
                      f"not show the fall ({last['lf1']:.4f} after pass 1's last forward, the line is under {FREE_LINE})")
    worst = min(rows, key=lambda r: r["lf1"])
    return "ii", (f"verdict (ii): drift. Every fed forward keeps the head window of latent frame 1 at {II_LINE} or more (lowest "
                  f"{worst['lf1']:.4f} at {worst['fwd']}), and the free-running run shows the fall ({last['lf1']:.4f} after pass 1's last forward)")


def fmt(v):
    return " ".join(f"{x:.4f}" for x in v)


def table(r):
    how = "fed the authors' input before every forward" if r["mode"] == "fed" else "free-running"
    lines = [f"{r['name']} ({how}), blx04 job {r['job']}, "
             f"render {r['render_s']} s, warnings {r['warnings'] or 'none'}",
             "fwd   in-PCC pic  in-PCC snd  counts | head window, latent frames 0-6                 | whole frame, latent frames 0-6                 | lf1 - low(2-6) | sound x0"]
    for f in r["forwards"]:
        if "head" not in f:
            lines.append(f"{f['fwd']}  not saved ({f.get('missing')})")
            continue
        lines.append(f"{f['fwd']}  {f['in_pcc']:.7f}   {f.get('snd_in_pcc', float('nan')):.7f}   {'yes' if f['counts'] else 'no '}    | {fmt(f['head'])} | {fmt(f['whole'])} | "
                     f"{f['lf1'] - f['low26']:+.4f}{' <- line (i)' if f['line_i'] else ''} | {f.get('snd_x0_pcc', float('nan')):.4f}")
    names = {"kf1": "keyframe rows, small (ours, never fed)", "kf": "keyframe rows, full (ours, never fed)", "p1": "pass-1 rows handed to the upscaler",
             "up": "our upscaler's output of those rows", "lat": "rows the decode took"}
    for k, s in r["stages"].items():
        lines.append(f"  {names[k]} against {s['against']}: " + (f"head {fmt(s['head'])} | whole {fmt(s['whole'])}" if "head" in s else f"unread ({s['unread']}, shape {s['shape']})"))
    if r.get("fed_handoff"):
        lines.append(f"  hand-off: {r['fed_handoff'].get('result')}, our upscaled rows against the authors' before the swap: PCC {r['fed_handoff'].get('ours_pcc')}")
    return lines


def main(labels):
    doc, lines = {"reference": str(REF), "requests": [], "verdicts": {}}, [
        "task 1466: per-forward rows, our x0 against the authors' (ComfyUI code, fp32, blx04's CPU; hedgehog ex4, seed 44, 22 frames, 1344x768).",
        "PCC by latent frame; latent frame 0 is the start picture's, 1 the first after it. Head window: rows 13-23 cols 10-20 (pass 1), rows 20-34 cols 15-29 (pass 2), slice bounds with the last excluded.",
        "PCC rows locate a difference; the picture verdict stays the head-dip measure D with its crops. Lines: Addendum 12 of RULE.txt.", ""]
    for label in labels:
        free, fed = request(label, "free"), request(label, "fed")
        for r in (free, fed):
            if r:
                doc["requests"].append(r)
                lines += table(r) + [""]
        if free or fed:
            letter, text = verdict(free, fed)
            doc["verdicts"][label] = {"letter": letter, "text": text}
            lines += [f"{label}: {text}", ""]
    if not doc["requests"]:
        print("cmp1466: no request of", labels, "is kept under", OUT)
        return 4
    (HERE / "forwards1466.json.tmp").write_text(json.dumps(doc, indent=1))
    (HERE / "forwards1466.json.tmp").replace(HERE / "forwards1466.json")
    (HERE / "forwards1466.txt.tmp").write_text("\n".join(lines))
    (HERE / "forwards1466.txt.tmp").replace(HERE / "forwards1466.txt")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["full", "srv"]))

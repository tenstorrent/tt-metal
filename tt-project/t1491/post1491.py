#!/usr/bin/env python3
"""post1491.py [--out DIR] <arm>=<label> ...     e.g. D=dn1 L=lo1

Task 1491's copy of tt-project/t1474/post1474.py: every arm is dense (his dense column), and each clip's start noise
is also set beside task 1474's clip of the same token under REF (flashlb1, read only): column noise=1474.

Rows of task 1474's timing cells from the driver's records (/home/smarton/fasth3/data/t1491/out/<label>/results.jsonl),
beside the author's table. Timed clips only: not the warm clip, not the first clip of its kind or of the process.
A cell = (request row, seconds): e first + last keyframe, a first keyframe, t from text; 124/243/362 frames = 5/10/15 s.
Per cell: median (min-max) of the whole call, the same with a text encode in every clip (the port skips the encoder
from a prompt's third run on: median(call - encode) + the largest encode seen), every forward's median seconds, the
stages, the rest (call minus stages), host load, and whether the arm's start noise equals arm D's (same token).
Sparse arms (P, LP, V, LV, LT, BV) stand beside his sparse column, dense arms (D, X, LD) beside his dense column. Reads files only.
"""
import json
import statistics as st
import sys
from pathlib import Path

Q = Path("/home/smarton/fasth3/data/t1491/out")
REF = Path("/home/smarton/fasth3/data/t1474/out/flashlb1")


def ref_noise(clip, label):
    f = REF / (clip.replace(label, REF.name, 1) + ".json")
    return json.loads(f.read_text()).get("noise_sha256") if f.exists() else None
HIS = {  # his table, relayed from a picture of 09:12 PST 12-07: (sparse, dense), 6 forwards
    ("t", 124): (4.54, 5.80), ("t", 243): (10.44, 13.54), ("t", 362): (21.14, 24.58),
    ("a", 124): (5.58, 7.06), ("a", 243): (11.40, 14.20), ("a", 362): (21.33, 25.17),
    ("e", 124): (6.27, 8.09), ("e", 243): (12.87, 15.22), ("e", 362): (21.57, 27.77),
}
ROW = {"t": "from text", "a": "first keyframe", "e": "first + last"}
SEC = {124: 5, 243: 10, 362: 15}
MODE = {"start + last frame (image=, last_image=)": "e"}


def mode_of(r):
    m = r["mode"]
    return MODE.get(m) or ("a" if "image=" in m else "t")


def load(label):
    recs = {}
    f = Q / label / "results.jsonl"
    for line in f.read_text().splitlines() if f.exists() else []:
        r = json.loads(line)
        recs[r["clip"]] = r  # the last record of a clip wins
    return recs


def dur(m, k):
    return m[f"{k}:end"] - m[f"{k}:start"] if f"{k}:end" in m and f"{k}:start" in m else 0.0


def med(v):
    return round(st.median(v), 3)


def cell_rows(arm, label, recs, dense):
    out = []
    cells = {}
    for r in recs.values():
        if r.get("warm_up_clip") or r.get("first_of_kind_in_process") or r.get("first_clip_of_process"):
            continue
        cells.setdefault((r["case"], mode_of(r), r["request"]["num_frames"]), []).append(r)
    for (case, mode, n), rs in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        call = [r["call_s"] for r in rs]
        enc = [dur(r["marks"], "encoder") for r in rs]
        fw = []
        for r in rs:
            t = [r["marks"]["denoising:start"]] + r["step_t"]
            fw.append([b - a for a, b in zip(t, t[1:])])
        stages = {k: med([dur(r["marks"], k) for r in rs]) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")}
        same = None
        if dense is not None:
            pairs = [(r, dense.get(r["clip"].replace(label, dense_label, 1))) for r in rs]
            same = all(d is not None and d["noise_sha256"] == r["noise_sha256"] for r, d in pairs)
        row = {
            "arm": arm, "label": label, "case": case, "row": ROW[mode], "mode": mode, "frames": n, "seconds": SEC.get(n),
            "clips": len(rs), "seeds": sorted(r["seed"] for r in rs), "jobs": sorted({r["job"] for r in rs}),
            "call_s": med(call), "call_min": min(call), "call_max": max(call),
            "call_enc_s": round(st.median([c - e for c, e in zip(call, enc)]) + max(enc), 3),
            "forwards_s": [med([f[i] for f in fw]) for i in range(len(fw[0]))],
            "stages_s": stages, "rest_s": round(med(call) - sum(stages.values()), 3),
            "load1": [round(min(r["host"]["load1"] for r in rs), 1), round(max(r["host"]["load1"] for r in rs), 1)],
            "at": [min(r["at"] for r in rs), max(r["at"] for r in rs)], "noise_equals_D": same,
            "noise_equals_1474": all(ref_noise(r["clip"], label) == r["noise_sha256"] for r in rs),
        }
        if case != "cam" and (mode, n) in HIS:
            sparse = False  # task 1491: every arm is dense
            row["his_s"] = HIS[(mode, n)][0 if sparse else 1]
            row["his_column"] = "sparse" if sparse else "dense"
            row["ratio_to_his"] = round(row["call_enc_s"] / row["his_s"], 3)
        out.append(row)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    outdir = Path(args.pop(args.index("--out") + 1)) if "--out" in args else None
    args = [a for a in args if a != "--out"]
    arms = dict(a.split("=", 1) for a in args)
    dense_label = arms.get("D")
    dense = load(dense_label) if dense_label else None
    rows = []
    for arm, label in arms.items():
        rows += cell_rows(arm, label, load(label), dense if arm != "D" else None)
    lines = ["arm row                s  case clips call_s (min-max)       with-encode  his   ratio  forwards s                      "
             "enc  pic  denoise audio decode rest  load1      noise=D noise=1474"]
    for r in rows:
        s = r["stages_s"]
        lines.append(
            f'{r["arm"]:<3} {r["row"]:<14} {r["seconds"] or r["frames"]:>3}  {r["case"]:<4} {r["clips"]:>3}   '
            f'{r["call_s"]:>6.2f} ({r["call_min"]:.2f}-{r["call_max"]:.2f})  {r["call_enc_s"]:>6.2f}  '
            f'{r.get("his_s", "-"):>6} {r.get("ratio_to_his", "-"):>6}  {" ".join(f"{x:.2f}" for x in r["forwards_s"]):<31} '
            f'{s["encoder"]:.2f} {s["vae_encode"]:.2f} {s["denoising"]:>6.2f}  {s["audio"]:.2f}  {s["vae"]:.2f}  {r["rest_s"]:>5.2f} '
            f'{r["load1"][0]:.0f}-{r["load1"][1]:.0f}  {r["noise_equals_D"]} {r["noise_equals_1474"]}')
    for arm, label in arms.items():
        f = Q / label / "load.txt"
        if f.exists():
            lines.append(f"{arm} {label} job loads (job, start|end, epoch, 1/5/15 min): " + "; ".join(f.read_text().splitlines()))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "ROWS-time-1491.txt").write_text(text)
        (outdir / "ROWS-time-1491.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

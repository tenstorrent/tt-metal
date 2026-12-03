"""Task 1182, step 2b: forward 1 of the ErosMax low-step file on the text scene, block by block, EQUAL TEXT ROWS.

  python -I -B cmp1182.py <comfy dir> <device out dir> <out txt>

A copy of tt-project/t1176/cmp1176.py. What differs: <comfy dir> is blocks1182.py's output, ComfyUI's forward 1 with
the device's own 270 text rows put in at the entry of block 1 (so its output is not ComfyUI's saved one, and the
check is that the swap was made and all 50 blocks were saved); only device run 1 is read (task #1176 found run 2
bit-equal to it and removed its rows); the gate asks all three kinds of row, text too, and a miss ends the report.

<comfy dir>       in.npy (the rows that enter block 1, text rows the device's), b00.npy .. b49.npy (each block's
                  output), layout.json (the text, audio and video row spans), done.json.
<device out dir>  task #1176's drive_t1176.py output: <name>.1.blocks/ with in.all.pt and b00.pt .. b49.pt (blx04
                  job 289) and the run's <name>.1.json record.

For every block and each of the audio, video and text rows: PCC and relative error (|a - b| / |b|) of the device
against this ComfyUI run. The gate: the rows that enter block 1 must agree at PCC 0.9999 or more, all three kinds.
Reads only (.npy with pickle off, torch.load weights_only); writes <out txt> and <out txt>.json.
"""
import json
import math
import os
import pathlib
import sys

import numpy as np
import torch

BLOCKS = 50
GATE = 0.9999
LEVELS = (0.9999, 0.999, 0.99, 0.95)
NAME = "v1t.rb-c4r-r-f8-x-s42"
KINDS = ("audio", "video", "text")


def pair(a, b):
    """PCC and relative error of a against b, over every element, in float64."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    nb = float(np.linalg.norm(b))
    rel = float(np.linalg.norm(a - b) / nb) if nb else None
    a0, b0 = a - a.mean(), b - b.mean()
    den = math.sqrt(float(a0 @ a0) * float(b0 @ b0))
    return (float(a0 @ b0) / den if den else None), rel  # None: a constant side, no PCC


def row_pcc(a, b):
    """Median and lowest of the PCC of each row of a against the same row of b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a0 * a0).sum(axis=1) * (b0 * b0).sum(axis=1))
    p = ((a0 * b0).sum(axis=1) / np.where(den > 0, den, np.nan))[den > 0]
    return (float(np.median(p)), float(p.min())) if p.size else (None, None)


def dev(path):
    return torch.load(path, map_location="cpu", weights_only=True).to(torch.float32).numpy()


def fmt(v, digits=6):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def first_below(rows, key, level):
    for r in rows:
        if r["block"] > 0 and r.get(key) is not None and r[key] < level:
            return r["block"]
    return None


def main():
    comfy, out, txt = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    lines, data = [], {"task": 1182, "comfy": str(comfy), "device": str(out), "gate_level": GATE}

    def say(s=""):
        lines.append(s)

    layout = json.loads((comfy / "layout.json").read_text())
    spans = {k: (int(a), int(b)) for a, b, k in layout["segments"]}
    counts = {k: b - a for k, (a, b) in spans.items()}
    done = json.loads((comfy / "done.json").read_text()) if (comfy / "done.json").exists() else None
    row = (done or {}).get("row") or {}
    swap = row.get("swap") or {}
    comfy_ok = bool(done) and done.get("exit") == 0 and swap.get("audio_video_rows_unchanged") is True and row.get("blocks_saved") == BLOCKS
    data["comfy_done"] = done
    say("Task 1182: forward 1 of the ErosMax low-step file (v1t), text scene c4, seed 42, 448x256, block by block,")
    say("the device (blx04 job 289, task #1176's kept rows) against ComfyUI fed the device's own 270 text rows (fp32, CPU)")
    say(f"ComfyUI rows: {comfy} ({layout['seq_len']} rows x {layout['hidden']}, {layout['dtype']}; "
        + ", ".join(f"{k} rows {a}-{b}" for k, (a, b) in spans.items()) + ")")
    say("ComfyUI hooked forward: " + (f"text rows {swap.get('rows')} replaced by the device's (the device's against ComfyUI's own: "
        f"PCC {fmt((swap.get('text_device_vs_comfy') or {}).get('pcc'), 7)}), audio and video rows ComfyUI's own (unchanged: "
        f"{swap.get('audio_video_rows_unchanged')}), {row.get('blocks_saved')} blocks saved" if comfy_ok else
        f"the swap or the block saves are NOT proven (done.json: {json.dumps(done)[:300]}): these rows do not count"))
    for stream in ("audio", "video"):
        c = row.get("clean_" + stream) or {}
        say(f"  its clean estimate against ComfyUI's saved x0-0 (what the device's text rows alone cost in fp32), {stream}: "
            f"PCC {fmt(c.get('pcc'), 7)}, rel err {fmt(c.get('rel_err'))}, scale {fmt(c.get('scale'), 5)}")

    runs = {}
    for r in ("1",):
        d = out / f"{NAME}.{r}.blocks"
        rec = json.loads((out / f"{NAME}.{r}.json").read_text()) if (out / f"{NAME}.{r}.json").exists() else {}
        have = d.is_dir() and (d / "in.all.pt").exists() and all((d / f"b{i:02d}.pt").exists() for i in range(BLOCKS))
        blk = rec.get("blk") or {}
        say(f"device run {r}: {d} " + ("complete" if have else "INCOMPLETE (left out)") + f"; job {rec.get('job')}, "
            f"warnings {rec.get('warnings')}, read-back {json.dumps(blk)[:400]}"
            + (f", read-back error {rec.get('blk_error')}" if rec.get("blk_error") else ""))
        if rec.get("arm_env") is not None:
            say(f"device run {r} switches: {json.dumps(rec.get('arm_env'))[:600]}")
        if have:
            n = blk.get("n")
            runs[r] = {"dir": d, "n": int(n) if n else None, "rec": rec}
    data["runs"] = {r: {"n": v["n"], "job": v["rec"].get("job"), "warnings": v["rec"].get("warnings"),
                        "blk": v["rec"].get("blk"), "arm_env": v["rec"].get("arm_env")} for r, v in runs.items()}
    if not runs:
        say("no complete device run: nothing to compare")
        return finish(txt, lines, data, 3)

    A, V = counts["audio"], counts["video"]
    for r, v in runs.items():
        if v["n"] is None:
            v["n"] = int(layout["seq_len"])
            say(f"device run {r}: the real row count was not read back; taken as ComfyUI's {v['n']}")
        v["spans"] = {"text": (0, v["n"] - V - A), "audio": (v["n"] - V - A, v["n"] - V), "video": (v["n"] - V, v["n"])}
        say(f"device run {r} real rows: {v['n']} (text {v['n'] - V - A}, audio {A}, video {V})")
    kinds = [k for k in KINDS if k != "text" or all(v["n"] - V - A == counts["text"] for v in runs.values())]
    if "text" not in kinds:
        say(f"text rows: the device has {[v['n'] - V - A for v in runs.values()]}, ComfyUI {counts['text']}: not compared row by row")

    def seg(x, sp, k):
        a, b = sp[k]
        return x[a:b]

    rows = []
    for i in range(-1, BLOCKS):
        tag_c, tag_d = ("in.npy", "in.all.pt") if i < 0 else (f"b{i:02d}.npy", f"b{i:02d}.pt")
        c = np.load(comfy / tag_c, allow_pickle=False)
        d = {r: dev(v["dir"] / tag_d) for r, v in runs.items()}
        rec = {"block": i + 1}
        for k in kinds:
            ck = seg(c, spans, k)
            for r, v in runs.items():
                dk = seg(d[r], v["spans"], k)
                if dk.shape != ck.shape:
                    rec[f"{k}_r{r}_shape"] = [list(dk.shape), list(ck.shape)]
                    continue
                rec[f"{k}_r{r}_pcc"], rec[f"{k}_r{r}_rel"] = pair(dk, ck)
                rec[f"{k}_r{r}_rowmed"], rec[f"{k}_r{r}_rowmin"] = row_pcc(dk, ck)
                rec[f"{k}_r{r}_norm"], rec[f"{k}_c_norm"] = float(np.linalg.norm(dk.astype(np.float64))), float(np.linalg.norm(ck.astype(np.float64)))
            if len(runs) == 2:
                d1, d2 = seg(d["1"], runs["1"]["spans"], k), seg(d["2"], runs["2"]["spans"], k)
                if d1.shape == d2.shape:
                    rec[f"{k}_rr_pcc"], rec[f"{k}_rr_rel"] = pair(d1, d2)
                    rec[f"{k}_rr_equal"] = bool(np.array_equal(d1, d2))
        if i < 0:  # the gate's own detail: by width quarter (the device's 4 width shards), on the entry rows
            for k in kinds:
                for r, v in runs.items():
                    dk, ck = seg(d[r], v["spans"], k), seg(c, spans, k)
                    if dk.shape == ck.shape:
                        w = ck.shape[1] // 4
                        rec[f"{k}_r{r}_quarters"] = [fmt(pair(dk[:, q * w:(q + 1) * w], ck[:, q * w:(q + 1) * w])[0]) for q in range(4)]
        rows.append(rec)
    data["rows"] = rows

    first = runs and sorted(runs)[0]
    say()
    entry = rows[0]
    gate = {k: {r: entry.get(f"{k}_r{r}_pcc") for r in runs} for k in kinds}
    data["gate"] = gate
    ok = all(p is not None and p >= GATE for k in ("audio", "video") for p in gate[k].values())
    for k in kinds:
        for r, v in runs.items():
            rec_k = np.array_equal(seg(dev(v["dir"] / "in.all.pt"), v["spans"], k), seg(np.load(comfy / "in.npy", allow_pickle=False), spans, k))
            entry[f"{k}_r{r}_bit_equal"] = bool(rec_k)
    ok_text = "text" in kinds and all(p is not None and p >= GATE for p in gate["text"].values())
    say(f"GATE (the rows that enter block 1, device against ComfyUI, PCC {GATE} or more):")
    for k in kinds:
        say(f"  {k:5s} " + "; ".join(f"run {r}: PCC {fmt(entry.get(f'{k}_r{r}_pcc'), 7)}, rel err {fmt(entry.get(f'{k}_r{r}_rel'))}, "
            f"median row PCC {fmt(entry.get(f'{k}_r{r}_rowmed'), 7)}, bit-equal {entry.get(f'{k}_r{r}_bit_equal')}, "
            f"by width quarter {entry.get(f'{k}_r{r}_quarters')}" for r in runs))
    say("  audio and video: " + ("PASS" if ok else "FAIL: the rows already differ before block 1; no later block counts")
        + ("; text: " + ("PASS" if ok_text else "FAIL (the text rows are not the device's own)") if "text" in kinds else "; text: not compared (row counts differ)"))
    data["gate_pass"], data["gate_text_pass"] = ok, (ok_text if "text" in kinds else None)
    if not (ok and ok_text):
        say("the gate is missed: the report ends here, no block is read")
        return finish(txt, lines, data, 5)

    for k in kinds:
        say()
        say(f"{k.upper()} rows ({counts[k]} x {layout['hidden']}), block 0 = the rows that enter block 1")
        say("block | run 1 vs ComfyUI: PCC  rel err  row-median PCC | run 2 vs ComfyUI: PCC  rel err | run 1 vs run 2: PCC  rel err | run-to-run rel err / run 1 rel err | norm ComfyUI  norm run 1")
        for r in rows:
            g = lambda key, digits=6, r=r: fmt(r.get(f"{k}_{key}"), digits)
            ratio = (r[f"{k}_rr_rel"] / r[f"{k}_r1_rel"]) if r.get(f"{k}_rr_rel") is not None and r.get(f"{k}_r1_rel") else None
            say(f"{r['block']:5d} | {g('r1_pcc')}  {g('r1_rel')}  {g('r1_rowmed')} | {g('r2_pcc')}  {g('r2_rel')} | {g('rr_pcc', 7)}  {g('rr_rel')} | "
                f"{fmt(ratio, 3)} | {g('c_norm', 1)}  {g('r1_norm', 1)}")

    say()
    say("READING (PCC over every element of the rows; 'leaves' = the first block whose output is under the level)")
    summary = {}
    for k in kinds:
        for r in runs:
            lv = {str(level): first_below(rows, f"{k}_r{r}_pcc", level) for level in LEVELS}
            summary[f"{k}_r{r}_first_below"] = lv
            say(f"  {k:5s} run {r} vs ComfyUI: first block under " + ", ".join(f"{level}: {lv[str(level)] or 'none'}" for level in LEVELS)
                + f"; after block {BLOCKS}: PCC {fmt(rows[-1].get(f'{k}_r{r}_pcc'))}, rel err {fmt(rows[-1].get(f'{k}_r{r}_rel'))}")
        key = f"{k}_r{first}_rel"
        steps = [(rows[j][key] - rows[j - 1][key], rows[j]["block"]) for j in range(1, len(rows)) if rows[j].get(key) is not None and rows[j - 1].get(key) is not None]
        if steps:
            top = sorted(steps, reverse=True)[:5]
            summary[f"{k}_largest_rises"] = [[b, round(s, 6)] for s, b in top]
            say(f"  {k:5s} largest one-block rises of run {first}'s rel err: " + ", ".join(f"block {b} (+{s:.4f})" for s, b in top))
        if len(runs) == 2:
            rr = [(r.get(f"{k}_rr_rel"), r.get(f"{k}_r1_rel"), r["block"], r.get(f"{k}_rr_pcc"), r.get(f"{k}_rr_equal")) for r in rows]
            same = [b for _, _, b, _, eq in rr if eq]
            worst = max((x for x in rr if x[0] is not None), key=lambda x: x[0], default=None)
            last = rr[-1]
            summary[f"{k}_run_to_run"] = {"bit_equal_blocks": len(same), "worst_rel": worst and [worst[2], worst[0], worst[3]],
                                          "last": [last[0], last[1], last[3]]}
            say(f"  {k:5s} run 1 vs run 2: bit-equal on {len(same)} of {len(rr)} rows of this table"
                + (f"; largest rel err {fmt(worst[0])} at block {worst[2]} (PCC {fmt(worst[3], 7)})" if worst else "")
                + (f"; after block {BLOCKS}: rel err {fmt(last[0])} against {fmt(last[1])} for run 1 vs ComfyUI"
                   + (f" (ratio {last[0] / last[1]:.3f})" if last[0] is not None and last[1] else "") if last[0] is not None else ""))
    data["summary"] = summary
    return finish(txt, lines, data, 0 if comfy_ok else 4)


def finish(txt, lines, data, code):
    for path, text in ((txt, "\n".join(lines) + "\n"), (pathlib.Path(str(txt) + ".json"), json.dumps(data, indent=1) + "\n")):
        part = pathlib.Path(str(path) + ".part")
        part.write_text(text)
        os.replace(part, path)
    print("\n".join(lines))
    print(f"CMP1182 {'ok' if code == 0 else f'ended ({code})'}: {txt}")
    return code


if __name__ == "__main__":
    sys.exit(main())

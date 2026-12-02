#!/usr/bin/env python3
"""table1115.py: TABLE.txt of the result folder, from rows.jsonl (post1115.py) and judged.json (the stills, read by an AI).

judged.json: {"<clip name>": {"P2": true|false, "P4": true|false, "background": "<what the stills show>", "note": "..."}}.
A cell (model, steps, case) passes RULE.txt when both seeds pass A1 (P1, P2, P4) and A2 (P1-P4); a clip with no
judgement yet counts as open, never as a pass. Run with `python -I`."""
import json
from collections import defaultdict
from pathlib import Path

OUT = Path("/home/smarton/fasth3/private/ref-anchor")
MODEL = {"m": "Mystic", "t": "Turbo", "lx": "LightX2V"}
YARD = ("fl2v yardstick (the same measure on served-recipe Mystic fl2v clips of ex2, seed 4243, t979): "
        "8 steps frame 0 NCC 0.985 PSNR 24.1 dB, frame 8 NCC 0.540; 4 steps frame 0 NCC 0.985 PSNR 24.0 dB, frame 8 NCC 0.550.")


def mark(v):
    return {True: "pass", False: "MISS", None: "-"}.get(v, "open")


def main():
    rows = [json.loads(x) for x in (OUT / "rows.jsonl").read_text().splitlines()]
    judged = json.loads((OUT / "judged.json").read_text()) if (OUT / "judged.json").exists() else {}
    text = ["H3 reference job (ref2va) with a start and a last picture, 6 s 1344x768 (task 1115).",
            "Measures by /home/smarton/chat-run/fsheet.py on the x264 veryfast crf 17 export (the served stream recipe).",
            "Pass rule: RULE.txt beside this file (P1 frame 0 NCC > 0.90; P2 no jump or fade after frame 0; P3 last frame NCC > 0.90;",
            "P4 the character follows the sheet; a cell passes when both seeds pass A1 and A2). P2, P4 and the background are read",
            "from the strips' stills by an AI. No VBench. " + YARD,
            "Ceiling: a reference-only clip against its own frames 0 and last (the START and LAST pictures of its cell).", ""]
    head = f"{'clip':<24}{'model':<9}{'steps':<6}{'case':<5}{'seed':<5}{'request':<22}{'attention':<10}{'tree':<13}" \
           f"{'f0 NCC':<8}{'f0 dB':<7}{'f8 NCC':<8}{'last NCC':<9}{'last dB':<8}{'P1':<5}{'P2':<5}{'P3':<5}{'P4':<5}clip verdict"
    text += [head, "-" * len(head)]
    cells = defaultdict(list)
    notes = []
    for r in rows:
        j = judged.get(r["name"], {})
        anchors = r["anchors"]
        request = "sheet only" if not anchors else f"{r['design'].split(' ')[0].rstrip(':')}: sheet+{'+'.join(anchors)}"
        by_request = r["attention"].startswith("dense by request")  # H3_SOL_DENSE_JOB=1: a row of its own, in no cell
        attention = "dense-job" if by_request else "dense" if r["attention"].startswith("dense") else "sol"
        p1, p3 = r["P1"], r["P3"]
        p2, p4 = (j.get("P2", "open"), j.get("P4", "open")) if anchors else (None, None)
        need = [p1, p2, p4] + ([p3] if "last" in anchors else [])
        verdict = "-" if not anchors else "open" if "open" in need else "pass" if all(need) else "MISS"
        last = (f"{r['ncc_last']:<9.3f}{r['psnr_last']:<8.1f}" if "ncc_last" in r else f"{'-':<9}{'-':<8}")
        text.append(f"{r['name']:<24}{MODEL.get(r['label'], r['label']):<9}{r['forwards']:<6}{r['case']:<5}{r['seed']:<5}{request:<22}{attention:<10}"
                    f"{r['tree'][:12]:<13}{r['ncc_first']:<8.3f}{r['psnr_first']:<7.1f}{r['ncc_frame8']:<8.3f}{last}"
                    f"{mark(p1):<5}{mark(p2):<5}{mark(p3):<5}{mark(p4):<5}{verdict}")
        if anchors and not by_request and r["design"].startswith("A"):
            cells[(r["label"], r["forwards"], r["case"])].append((r["seed"], tuple(anchors), verdict))
        if j.get("background") or j.get("note"):
            notes.append(f"{r['name']}: background: {j.get('background', '-')}" + (f"; {j['note']}" if j.get("note") else ""))
    text += ["", "Attention: sol = the model's serving worker sets Sol (Mystic) and the job ran its pattern; dense = every forward dense, the",
             "tree's own choice for the job (the model's worker has no Sol setting); dense-job = dense asked for this request (H3_SOL_DENSE_JOB=1).",
             "", "Cells (design A, attention as serving's worker of the model runs the job; both seeds on A1 = sheet+first and A2 = sheet+first+last):"]
    for (label, forwards, case), clips in sorted(cells.items()):
        have = {(seed, anchors): v for seed, anchors, v in clips}
        seeds = sorted({s for s, _ in have})
        full = len(seeds) >= 2 and all((s, a) in have for s in seeds for a in (("first",), ("first", "last")))
        verdicts = set(have.values())
        cell = "MISS" if "MISS" in verdicts else "open (clips or judgements missing)" if not full or "open" in verdicts else "pass"
        text.append(f"  {MODEL.get(label, label)} {forwards} steps, {case}: {cell} ({len(clips)} clips, seeds {seeds})")
    if notes:
        text += ["", "Stills (by an AI):"] + ["  " + n for n in notes]
    extra = OUT / "TABLE-notes.txt"
    if extra.exists():
        text += ["", extra.read_text().rstrip()]
    tmp = OUT / ".TABLE.txt.tmp"
    tmp.write_text("\n".join(text) + "\n")
    tmp.replace(OUT / "TABLE.txt")
    print("\n".join(text))


if __name__ == "__main__":
    main()

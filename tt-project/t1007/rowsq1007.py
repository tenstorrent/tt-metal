#!/usr/bin/env python
"""rowsq1007.py [--note]: the Chili side of t1007's 15 s Sol sheet (user msg 1613: "just re-render, including with chili").

Copies every timed clip of the 15 s cells into /home/smarton/fasth3/private/sol-mystic-15s-sheet/ and rewrites
rows.json there: one row a clip with id, fuse, orientation, job_kind, steps, arm, prompt (as sent), seed, inputs
(the image paths), render_s (the whole clip) and decode_s (the VAE decode section). The rows on the 0.25 file
(out025-<goq.commit>/) lie in the folder itself; the two cells rendered on the 0.75 file before the switch lie in
fuse075/ and carry fuse '0.75 fuse, not served'. Safe to rerun; CPU only, seconds.
--note: `ttp note` once per orientation when every Sol clip of its six 0.25 cells (text, start-frame and reference
jobs at 4 and 8 steps, 3 seeds) is in the sheet.
"""
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

G = Path("/home/smarton/fasth3/tt-metal")
D, R = G / "tt-project/t1007", Path("/home/smarton/fasth3/data/t1007")
S = Path("/home/smarton/fasth3/private/sol-mystic-15s-sheet")
OLD = "0.75 fuse, not served"
NEW = "0.25 fuse"
SEEDS = {0, 1, 2}


def _consts():
    out = {}
    for node in ast.parse((D / "drive_t1007.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("REFS5", "REFS5_AT"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def _sent(rec, cases, consts):
    """Prompt and inputs of a record written before the driver recorded them (jobs 275 and 279: reference cells)."""
    case = next(c for c in cases if c["ex"] == rec["ex"] and c["seed"] == rec["seed"])
    assert rec["job_kind"] == "ref" and rec["refs"] == 5, rec["cell"]
    prompt = case["h3_prompt"].replace(consts["REFS5_AT"], consts["REFS5"] + consts["REFS5_AT"])
    return prompt, [case["sheet"], case["last"]] + [f"{case['sheet']} crop x={x}..{x + 672}" for x in (0, 336, 672)]


def rows():
    sources = [(R / "out-d80644b84b67", OLD, "fuse075")]
    commit = D / "goq.commit"
    if commit.exists():
        sources.append((R / f"out025-{commit.read_text().strip()[:12]}", NEW, ""))
    consts, cases = _consts(), json.loads((R / "fixtures/cases.json").read_text())
    out = []
    for root, fuse, sub in sources:
        for log in sorted(root.glob("*/results.jsonl")):
            timed = {}
            for line in log.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("kind") == "timed" and (log.parent / f"{rec['tag']}.mp4").exists():
                    timed[rec["tag"]] = rec
            for tag, rec in sorted(timed.items()):
                prompt, inputs = (rec["prompt"], rec["inputs"]) if "prompt" in rec else _sent(rec, cases, consts)
                row_id = f"{rec['cell']}.{tag}"
                clip = Path(sub) / f"{row_id}.mp4"
                src, dst = log.parent / f"{tag}.mp4", S / clip
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst.with_suffix(".tmp"))
                    dst.with_suffix(".tmp").rename(dst)
                out.append({
                    "id": row_id, "fuse": fuse, "orientation": "portrait" if rec["height"] > rec["width"] else "landscape",
                    "job_kind": rec["job_kind"], "steps": rec["forwards"], "arm": rec["arm"], "prompt": prompt,
                    "seed": rec["seed"], "inputs": inputs, "render_s": rec["wall_s"],
                    "decode_s": rec["sections_s"].get("vae"), "clip": str(clip), "pipeline": rec["task"],
                    "frames": rec["frames"], "width": rec["width"], "height": rec["height"], "sol": rec["sol"],
                    "sol_env": rec["env"], "weights": rec["pipeline"].get("file"), "job": rec["job"], "utc": rec["utc"]})
    return out


def main():
    S.mkdir(parents=True, exist_ok=True)
    table = rows()
    (S / "rows.json.tmp").write_text(json.dumps(table, indent=1))
    (S / "rows.json.tmp").rename(S / "rows.json")
    print(f"rows.json: {len(table)} rows ({sum(r['fuse'] == NEW for r in table)} on the 0.25 file)")
    if "--note" not in sys.argv:
        return
    for orientation in ("portrait", "landscape"):
        have = {}
        for r in table:
            if r["fuse"] == NEW and r["orientation"] == orientation and r["arm"] == "sol":
                have.setdefault((r["job_kind"], r["steps"]), set()).add(r["seed"])
        cells = [(kind, steps) for kind in ("text", "image", "ref") for steps in (4, 8)]
        mark = S / f".noted-{orientation}"
        if all(have.get(cell) == SEEDS for cell in cells) and not mark.exists():
            mark.write_text("noted\n")
            pairs = sum(r["fuse"] == NEW and r["orientation"] == orientation and r["arm"] == "dense" for r in table)
            subprocess.run([str(G / "tt-project/harness/bin/ttp"), "note",
                            f"t1007: every {orientation} 15 s Sol clip on the 0.25 Mystic file is in the sheet: 18 Sol clips "
                            f"(text, start-frame and reference jobs at 4 and 8 steps, 3 seeds) and {pairs} dense pairs, "
                            f"with rows.json, in {S}/"], check=False)


if __name__ == "__main__":
    main()

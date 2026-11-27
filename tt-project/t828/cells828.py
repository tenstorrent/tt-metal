"""t828: the 16 cells of the dense-against-Sol sheet and where each clip comes from.

A cell is (model, frames, job type, seed). Dense and Sol of one cell always come from one source (one box, one
build, the same seed, prompt and input frames). Sources in order of preference: this task's own jobs (t828: both
arms in one job, on the tree with the race fix of task 794), then the clips tasks 772 and 807 made. Nothing here writes.
"""

from __future__ import annotations

import json
from pathlib import Path

D772 = Path("/home/smarton/fasth3/data/t772/out")
D807 = Path("/home/smarton/fasth3/data/t807/out/v1")
D828 = Path("/home/smarton/fasth3/data/t828/out")
VB807 = Path("/home/smarton/fasth3/data/t807/vb")
VB828 = Path("/home/smarton/fasth3/data/t828/vb")
PUB = Path("/home/smarton/fasth3/private/sol-sheet")
WORK = Path("/home/smarton/fasth3/data/t828")

MODELS = {"hyperflow": "HyperFlow", "eros": "10Eros-Max v1.0"}
LENGTH = {158: "6 s", 243: "10 s"}
JOB = {"t2v": "text", "fl2v": "image"}
# arm -> what it sets (dense steps of 8 forwards, dense layers, tau, sink tokens)
ARMS = {
    "hf": "Sol: first 2 steps dense, first 2 layers dense, tau 1.0, no sink tokens (NVIDIA's shipped recipe)",
    "d2": "Sol: first 2 steps dense, first 2 layers dense, tau 1.0, sink tokens on",
    "card13": "Sol: first 2 steps dense, all layers sparse, tau 1.13 (keeps 21% of key blocks), sink tokens on",
    "c@1.97": "Sol: first 2 steps dense, all layers sparse, tau 1.97 (keeps 10% of key blocks), sink tokens on",
}
MAIN = {"hyperflow": "hf", "eros": "card13"}
SECOND = {"hyperflow": "d2", "eros": "c@1.97"}
FAST = "subject_consistency,background_consistency,imaging_quality"
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")


def _sources(model, frames, task, seed):
    """[(source name, dense folder, {arm: folder}, note, vbench tag prefix or None)] in order of preference."""
    if model == "hyperflow":
        mine = D828 / "hf" / f"hyperflow_f{frames}"
        old = D772 / f"hyperflow_f{frames}"
        note = (
            "task 772, blx04, dense job 715 and Sol job 716 run back to back (d2: jobs 794/799), tree 60a701ca"
            if frames == 158
            else "task 772, blx04, one job (794/799), tree 60a701ca: the Sol clip predates the race fix of task 794 (before it two Sol "
            "runs of one seed differed at 10 s); replaced when this task's job ends"
        )
        return [
            ("t828", mine / "dense", {a: mine / a for a in ("hf", "d2")}, "this task, blx04, one job, tree 57a5048bffc1", None),
            ("t772", old / "dense", {a: old / a for a in ("hf", "d2")}, note, None),
        ]
    mine = D828 / "v1" / f"eros8_f{frames}"
    out = [("t828", mine / "dense", {a: mine / a for a in ("card13", "c@1.97")}, "this task, blx04, one job, tree 57a5048bffc1", None)]
    old = D807 / f"eros8_f{frames}"
    if frames == 158 and task == "t2v":
        out.append(
            ("t807", old / "dense", {a: old / a for a in ("card13", "c@1.97")}, "task 807, blx04, jobs 803/805 (c@1.97: 807), tree 57a5048bffc1", f"eros8_f158_%s_s{seed}")
        )
    if frames == 243 and task == "t2v":
        out.append(("t807", old / "dense.r1", {"card13": old / "card13.r1"}, "task 807, blx04, job 809, tree 57a5048bffc1; replaced when this task's job ends", None))
    return out


def _row(folder, task, seed):
    log = folder / "results.jsonl"
    if not log.exists():
        return None
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("kind") == "timed" and r.get("task") == task and r.get("seed") == seed]
    return rows[-1] if rows else None


def cells():
    out = []
    for model in ("eros", "hyperflow"):
        for frames in (158, 243):
            for task in ("t2v", "fl2v"):
                for seed in (0, 1):
                    cell = dict(id=f"{model}_f{frames}_{task}_s{seed}", model=model, frames=frames, task=task, seed=seed, source=None, arms=[])
                    for name, dense, arms, note, vbtag in _sources(model, frames, task, seed):
                        stem = f"{task}_s{seed}"
                        have = [a for a in (MAIN[model], SECOND[model]) if a in arms and (arms[a] / f"{stem}.mp4").exists() and _row(arms[a], task, seed)]
                        if (dense / f"{stem}.mp4").exists() and _row(dense, task, seed) and MAIN[model] in have:
                            cell.update(source=name, note=note, dense=str(dense / stem), dense_row=_row(dense, task, seed), vbtag=vbtag)
                            cell["arms"] = [dict(arm=a, stem=str(arms[a] / stem), row=_row(arms[a], task, seed)) for a in have]
                            break
                    out.append(cell)
    return out


def vb_logs(cell, arm):
    """{set: log path} of the VBench logs of one clip of a cell (arm 'dense' or a Sol arm). Task 807's own logs for
    the clips it scored; ours otherwise, tagged with the source so a replaced clip never keeps an old score."""
    if cell.get("vbtag"):
        return {s: VB807 / f"{cell['vbtag'] % arm}.{s}.log" for s in ("fast", "ms")}
    return {s: VB828 / f"{cell['id']}_{arm}_{cell['source']}.{s}.log" for s in ("fast", "ms")}


def vb_read(cell, arm):
    out = {}
    for log in vb_logs(cell, arm).values():
        if log.exists():
            for line in log.read_text(errors="replace").splitlines():
                if line.startswith("VB "):
                    out.update({k: v for k, v in json.loads(line[3:]).items() if k in DIMS})
    return out


if __name__ == "__main__":
    for c in cells():
        print(c["id"], c["source"], [a["arm"] for a in c["arms"]])

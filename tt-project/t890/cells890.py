"""t890: the saved clips and their names, shared by the post-processing scripts.

Arms whose clips are saved: dense (Sol off), sol (the served Sol setting), held (task 773's mode: the mask and the
pooled K/V of forward 1 reused by forwards 2 to 8) and maskheld (only the mask of forward 1 reused: what a plan cache
inside the sparse op needs). Clips: <out>/<arm>/<prompt>_s<seed>.mp4, .npy (waveform) and .y8.npy.
"""
import json
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t890")
O = R / "out"
VB = R / "vb"
SHEET = Path("/home/smarton/fasth3/private/held-masks-sheet")
ARMS = ("dense", "sol", "held", "maskheld")
TITLE = {
    "dense": "dense (Sol off)",
    "sol": "Sol (as served)",
    "held": "held (mask and pooled K/V of forward 1 reused)",
    "maskheld": "mask held (only the mask of forward 1 reused)",
}
CLIPS = (("fox", 0), ("fox", 1), ("fox", 2), ("ex5", 0))  # ex5: the speech prompt; maskheld has no fox seed 2
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"), ("dd", "dynamic_degree"))
DIMS = FAST.split(",") + ["motion_smoothness", "dynamic_degree"]


def stem(arm, prompt, seed):
    return str(O / arm / f"{prompt}_s{seed}")


def key(arm, prompt, seed):
    return f"{arm}__{prompt}_s{seed}"


def clips():
    """(key, arm, prompt, seed, stem) of every saved clip on disk."""
    for prompt, seed in CLIPS:
        for arm in ARMS:
            s = stem(arm, prompt, seed)
            if Path(s + ".mp4").exists() and Path(s + ".npy").exists():
                yield key(arm, prompt, seed), arm, prompt, seed, s


def scores():
    """key -> {dim: value} from the VB lines of the logs in VB."""
    got = {}
    for p in sorted(VB.glob("*.log")):
        k = p.name.rsplit(".", 2)[0]
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                d = json.loads(line[3:])
                d.pop("tag", None)
                got.setdefault(k, {}).update(d)
    return got


def records():
    log = O / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def save(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.rename(path)

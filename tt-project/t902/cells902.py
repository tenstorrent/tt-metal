"""t902: the saved clips and their names, shared by the post-processing scripts.

Arms: dense (Sol off), d3 (Sol, tau 1.13, sinks on, 3 dense steps) and d4 (the same with 4 dense steps).
Clips: /home/smarton/fasth3/data/t902/out/v1/<arm>/<prompt>_s<seed>.mp4, .npy (waveform) and .lat.npz; one line a
gen in <arm>/results.jsonl.
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path(os.environ.get("T902_R", "/home/smarton/fasth3/data/t902"))  # T902_R, T902_SHEET: a self-test's folders
O = R / "out" / "v1"
VB = R / "vb"
POST = R / "post"
SHEET = Path(os.environ.get("T902_SHEET", "/home/smarton/fasth3/private/sol-audio-cause"))
ARMS = ("dense", "d3", "d4")
DENSE_STEPS = {"dense": 8, "d3": 3, "d4": 4}  # of the 8 forwards
TITLE = {"dense": "dense (Sol off)", "d3": "Sol, 3 dense steps (tau 1.13, sinks on)", "d4": "Sol, 4 dense steps (tau 1.13, sinks on)"}
SHORT = {"dense": "dense", "d3": "Sol, 3 dense steps", "d4": "Sol, 4 dense steps"}
PROMPTS = ("door", "dog", "glass")
SEEDS = (0, 1)
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"), ("dd", "dynamic_degree"))
DIMS = FAST.split(",") + ["motion_smoothness", "dynamic_degree"]


def stem(arm, prompt, seed):
    return str(O / arm / f"{prompt}_s{seed}")


def key(arm, prompt, seed):
    return f"{arm}_{prompt}_s{seed}"


def clips():
    """(key, arm, prompt, seed, stem) of every saved clip on disk."""
    for prompt in PROMPTS:
        for seed in SEEDS:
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


def records(arm):
    log = O / arm / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def load(name):
    path = R / name
    return json.loads(path.read_text()) if path.exists() else None


def save(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.rename(path)

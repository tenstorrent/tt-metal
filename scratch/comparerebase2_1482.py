#!/usr/bin/env python3
"""Cell fast-landing: the records of the job on the landing head as rebased onto ltx-rt 74111facfc6f (label v1tl,
out/v1tl) beside those of job 111 on the head before that rebase, 7e2d14559ea1 (out/v1tl-7e2d14559ea1), same noise:
crc32 of the frames and sha256 of the final latent. The new base holds task 1487's second colour trim (e1004b93bcb6,
MINIMAX_H3_CHROMA_PICTURE_REF), on for the two-pass start-picture clip: for that clip job 012's frames (as decoded, no
trim, out/v1tl-fa1194d1e2ca) are trimmed here with the landing tree's own ChromaRampTrim and the start picture, and
set beside the new ones byte for byte. CPU only (fasth3-cpu). Last line: REBASE1482 pass|fail."""

import json, os, pathlib, re, sys
import numpy as np
from PIL import Image

R = pathlib.Path("/home/smarton/fasth3/data/t1482")
NEW, OLD = pathlib.Path(os.environ.get("T1482_NEW", R / "out/v1tl")), R / "out/v1tl-7e2d14559ea1"
DECODED = R / "out/v1tl-fa1194d1e2ca"  # job 012: the two-pass clip as decoded, before any trim
PICTURE = R / "frames/ex4-first.png"  # the two-pass clip's start picture, at clip size
HEAD = (pathlib.Path(__file__).resolve().parents[1] / "tt-project/t1482/LAND.sha").read_text()[:40]
TREE = R / f"tree-{HEAD[:12]}/models/tt_dit/pipelines/minimax_h3"
TWO = "ex4s-10-f8-2p-s44"
CLIPS = [f"ex4fl-10-f3r1-{arm}-s{seed}" for seed in (44, 42, 43) for arm in ("2e", "eo")]
CLIPS += ["ex2fl-10-f3r1-2e-s44", "ex2fl-10-f3r1-eo-s44", TWO]
WIDTH, HEIGHT = 1344, 768


def trimmed(clip: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """The clip after the landing tree's ChromaRampTrim with the start picture, handed out whole, and the trim's
    log lines."""
    policy, names = (TREE / "policy.py").read_text(), ("CHROMA_PICTURE_REF_GAINS", "CHROMA_RAMP_TRIM_GAINS")
    gains = "\n".join(re.search(rf"^{name} = \(.*\)", policy, re.M).group(0) for name in names)
    source, line = (TREE / "chroma_ramp.py").read_text(), "from .policy import " + ", ".join(names)
    assert line in source, line
    source = source.replace(line, gains)
    with Image.open(PICTURE) as image:
        assert image.mode == "RGB" and image.size == (WIDTH, HEIGHT), (image.mode, image.size)
        picture = np.array(image)
    space: dict = {}
    exec(compile(source, "chroma_ramp.py", "exec"), space)
    lines: list[str] = []
    out = clip.copy()
    space["ChromaRampTrim"](HEIGHT, None, lines.append, picture)(out)
    return out, lines


def logs(record: dict) -> list[str]:
    """Every log line a record holds (its *_log lists)."""
    return [str(x) for k, v in record.items() if k.endswith("_log") and isinstance(v, list) for x in v]


# The commit and broker job of each process of the new job (the driver's set-up rows).
setup = (
    [json.loads(x) for x in (NEW / "setup.jsonl").read_text().splitlines() if x.strip()]
    if (NEW / "setup.jsonl").exists()
    else []
)
# Only the load row of a process carries the switches; its end row lists what ran and what failed.
commits = {r.get("switches", {}).get("T1482_COMMIT") for r in setup if r.get("kind") == "load"}
ends = [r for r in setup if r.get("kind") == "end"]
clean = bool(ends) and not any(r.get(k) for r in ends for k in ("errors", "skipped", "stopped", "missing"))
print(json.dumps({"ended_clean": clean, "ran": sum(len(r.get("ran", [])) for r in ends)}))
print(
    json.dumps(
        {
            "job_commits": sorted(str(c)[:12] for c in commits),
            "jobs": sorted({str(r.get("job")) for r in setup}),
            "head": HEAD[:12],
        }
    )
)
ok = commits == {HEAD} and clean
for clip in CLIPS:
    new, old = NEW / f"v1tl-{clip}.json", OLD / f"v1tl-{clip}.json"
    if not new.exists() or not old.exists():
        print(json.dumps({"clip": clip, "missing": [str(p) for p in (new, old) if not p.exists()]}))
        ok = False
        continue
    n, o = json.loads(new.read_text()), json.loads(old.read_text())
    row = {
        "clip": clip,
        "frames_equal": n["crc32"] == o["crc32"],
        "latent_equal": n["latent_sha256"] == o["latent_sha256"],
        "noise_equal": n.get("noise_sha256") == o.get("noise_sha256"),
        "crc32": [n["crc32"], o["crc32"]],
        "colour_put_back": ["colour put back by one amount per channel" in json.dumps(r) for r in (n, o)],
        "chroma_log": [x for x in logs(n) if "chroma" in x.lower()][:3],
        "warnings_equal": n.get("warnings") == o.get("warnings"),
        "warnings": n.get("warnings"),
        "render_s": [n.get("render_s"), o.get("render_s")],
    }
    good = row["latent_equal"] and row["noise_equal"] and row["warnings_equal"] and commits == {HEAD}
    good = good and row["colour_put_back"][0] == row["colour_put_back"][1] == ("-2e-" in clip)
    if clip == TWO:
        shape = (-1, HEIGHT * 3 // 2, WIDTH)
        a = np.fromfile(NEW / f"v1tl-{clip}.yuv", np.uint8).reshape(shape)
        b = np.fromfile(DECODED / f"v1tl-{clip}.yuv", np.uint8).reshape(shape)
        d = json.loads((DECODED / f"v1tl-{clip}.json").read_text())
        row["latent_equal_job_012"] = n["latent_sha256"] == d["latent_sha256"]
        t, lines = trimmed(b)
        row["frames"] = [len(a), len(b)]
        row["trim_log"] = lines
        row["frames_changed_by_trim"] = int((t != b).reshape(len(b), -1).any(1).sum())
        row["luma_equal_as_decoded"] = bool(np.array_equal(a[:, :HEIGHT], b[:, :HEIGHT]))
        row["frames_equal_decoded_trimmed"] = bool(a.shape == t.shape and np.array_equal(a, t))
        good = good and row["frames_equal_decoded_trimmed"] and row["latent_equal_job_012"]
    else:
        good = good and row["frames_equal"]
    row["pass"] = bool(good)
    ok = ok and good
    print(json.dumps(row))
print("REBASE1482", "pass" if ok else "fail", "head", HEAD[:12])
sys.exit(0 if ok else 1)

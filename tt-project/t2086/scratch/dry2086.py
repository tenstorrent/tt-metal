"""Task 2086: a dry run of drive2086.py with no device and no model: the pipeline, its build and the tree's modules are
stand-ins, the request's files are the real ones (read only). It checks, on the arguments the pipeline call gets, that
every clip has its own arm's prompt, pictures and voice and its arm's reference list (start + last picture + voice, or
one plain picture + voice), that the kept encodes are empty at every call, the warm clip, the rows, the resume and the
stop on the time limit.

  python dry2086.py ../drive2086.py      (writes scratch/dry2086-out and dry2086-out-b and removes them)
"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import types
import wave
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True  # nothing is written beside the driver
DRV = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
OUT, OUT_B = HERE / "dry2086-out", HERE / "dry2086-out-b"
for d in (OUT, OUT_B):
    shutil.rmtree(d, ignore_errors=True)
FRAMES = 3
CALLS = []
EVERY = "J:42,M:42,HM:42,MK:42,PM:42,PHK:42,PHM:42,PMK:42"  # the one job's clips, in its order

# The plan, written out here and not read from the driver: arm -> (pictures, prompt, voice, form).
FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")  # job 432's request (the hedgehog scene)
MAN = Path("/home/smarton/fasth3/data/flash-voice-authors/in/voice")  # the man scene
K = Path("/home/smarton/fasth3/data/t2082/in")  # task 1785's one-speaker prompt
HEDGEHOG = dict(first=FX / "anchor-first.png", last=FX / "anchor-last.png", voice=FX / "voice.wav")
MANS = dict(first=MAN / "first.png", last=MAN / "last.png", voice=MAN / "voice.wav")
P432, PMAN, P1785 = FX / "prompt-served.txt", MAN / "prompt.txt", K / "prompt-1785.txt"
PLAN = {
    "J": (HEDGEHOG, P432, "fl"),
    "M": (MANS, PMAN, "fl"),
    "HM": (HEDGEHOG, PMAN, "fl"),
    "MK": (MANS, P1785, "fl"),
    "PM": (MANS, PMAN, "pl"),
    "PHK": (HEDGEHOG, P1785, "pl"),
    "PHM": (HEDGEHOG, PMAN, "pl"),
    "PMK": (MANS, P1785, "pl"),
}
# form -> (the row's `references`, the call's references as (kind, anchor), a stand-in packed length (job 461's))
FORMS = {
    "fl": (["first", "last", "voice"], [("image", "first"), ("image", "last"), ("audio", None)], (79872, 78205)),
    "pl": (["plain", "voice"], [("image", None), ("audio", None)], (76800, 76181)),
}
# One picture's noise is drawn before the video's, not two: a plain clip's start noise is not job 432's (job 461's
# plain clip at seed 42 had these hashes).
PLAIN_NOISE = {"cond_anchor": "ccf474aaa6d04b64996e", "video": "8373e3a61427c5c30516", "audio": "349daab088c9b032c4f4"}


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class Ref:
    """The tree's MiniMaxH3Reference (packing_ref2va.py): its fields and its own refusals."""

    def __init__(self, image=None, video=None, fps=None, audio=None, sample_rate=None, anchor=None):
        self.image, self.video, self.fps, self.audio, self.sample_rate, self.anchor = image, video, fps, audio, sample_rate, anchor
        media = [n for n in ("image", "video", "audio") if getattr(self, n) is not None]
        if media not in (["image"], ["video"], ["audio"], ["video", "audio"]):
            raise ValueError(f"a MiniMaxH3Reference must carry exactly one of image, video or audio, got {media}")
        if any(isinstance(getattr(self, n), (str, os.PathLike)) for n in media):
            raise ValueError("a path: this module never opens media files")
        if anchor is not None and (anchor not in ("first", "last") or media != ["image"]):
            raise ValueError(f"anchor must be 'first' or 'last', on an image reference, got {anchor!r} on {media}")

    @property
    def kind(self):
        return "image" if self.image is not None else "video" if self.video is not None else "audio"


def decode_reference_audio(path):
    with wave.open(str(path), "rb") as f:
        raw = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, f.getnchannels()).T
        return raw.astype(np.float32) / 32768.0, f.getframerate()


for pkg in ("models", "models.tt_dit", "models.tt_dit.tests", "models.tt_dit.tests.models", "models.tt_dit.pipelines"):
    _stub(pkg).__path__ = []
_stub("models.tt_dit.tests.models.minimax_h3").__path__ = []
_stub("models.tt_dit.pipelines.minimax_h3").__path__ = []
_stub("models.tt_dit.tests.models.minimax_h3.common", GALAXY_MESHES=[("mesh", {})])
_stub("models.tt_dit.tests.models.minimax_h3.common_av", weights_dir=lambda *a: "none")
_stub("models.tt_dit.pipelines.minimax_h3.packing_ref2va", MiniMaxH3Reference=Ref, decode_reference_audio=decode_reference_audio)


class Out:
    pass


class Seq:
    def __init__(self, padded, logical):
        self.padded, self.logical = padded, logical


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hash(b):
    return hashlib.sha256(b).hexdigest()


def load(clips, tag, out, late_after=None):
    """The driver, loaded anew with this run's settings. `late_after`: the time limit is 5 s away once that many
    clips of this run were rendered (a job that runs out of time between two clips)."""
    for k in [k for k in os.environ if k.startswith("T2086_")]:
        del os.environ[k]
    os.environ.update(T2086_OUT=str(out), T2086_CLIPS=clips, T2086_FRAMES=str(FRAMES), T2086_JOB=tag, T2086_FLASH="none")
    spec = importlib.util.spec_from_file_location(f"drive2086_{tag}", DRV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected, _ = mod._expected_noise()

    class Pipeline:
        def __init__(self):
            self._prompt_reuse, self._keyframe_reuse, self._reference_rows = {}, {}, {}
            self.last_seq_len, self.clips = None, 0

        def __call__(self, prompt, *, on_event, references, num_frames, height, width, num_inference_steps, seed):
            assert not (self._prompt_reuse or self._keyframe_reuse or self._reference_rows), "a kept encode at the call"
            self._prompt_reuse["p"] = self._keyframe_reuse["k"] = self._reference_rows["r"] = 1
            assert (num_frames, height, width, num_inference_steps) == (FRAMES, 768, 1344, 7) and callable(on_event)
            assert isinstance(prompt, str) and all(isinstance(r, Ref) for r in references)
            refs = []
            for r in references:
                if r.kind == "image":
                    assert isinstance(r.image, Image.Image) and (r.image.mode, r.image.size) == ("RGB", (1344, 768))
                    refs.append({"kind": "image", "anchor": r.anchor, "sha": _hash(r.image.tobytes())})
                else:
                    assert r.kind == "audio" and r.audio.ndim == 2 and r.audio.dtype == np.float32
                    refs.append({"kind": "audio", "anchor": r.anchor, "sha": _hash(r.audio.tobytes()), "rate": r.sample_rate})
            form = [(r["kind"], r["anchor"]) for r in refs]
            CALLS.append(
                {
                    "tag": tag,
                    "seed": seed,
                    "prompt": prompt,
                    "refs": refs,
                    "form": form,
                    "sound_keys": [k for k in mod.SOUND_KEYS if k in os.environ],
                }
            )
            fl = form == FORMS["fl"][1]
            self.last_seq_len = Seq(*FORMS["fl" if fl else "pl"][2])
            # the start noise as the tree draws it: job 432's with two pictures at seed 42, another with one picture
            draw = (dict(expected) if fl else dict(PLAIN_NOISE)) if seed == 42 else {"cond_anchor": "a", "video": "v", "audio": "s"}
            mod._DRAWS.append(draw)
            lat = np.full((2, 2), seed, dtype=np.float32)
            mod._LAT.update({"vae-latent": lat, "final-video": lat, "condition_rows": 0, "latent_frames_h_w": [1, 1, 1]})
            if seed != mod.WARM_SEED:
                self.clips += 1
                if late_after and self.clips == late_after:
                    mod.DEADLINE = time.time() + 5.0
            o = Out()
            o.video = np.full((FRAMES, 768 * 3 // 2, 1344), seed % 251, dtype=np.uint8)
            o.audio = np.full((1, 2, 3200), 0.25, dtype=np.float32)
            o.sampling_rate = 32000
            return o

    pins = {"tree_commit": "dry", "no_leaf": True}
    mod._build = lambda mesh: (Pipeline(), None, pins, [1])
    return mod


class Mesh:
    shape = "dry"


def run(clips, tag, out=OUT, deadline=None, late_after=None):
    mod = load(clips, tag, out, late_after)
    if deadline:
        mod.DEADLINE = time.time() + deadline
    for k in mod.SOUND_KEYS:  # a sound key left in the environment must not reach the model's load or a request
        os.environ[k] = "1"
    before = len(CALLS)
    mod.test_f2086(Mesh(), None)
    assert len(CALLS) == before or not [k for k in mod.SOUND_KEYS if k in os.environ], "a sound key after a run with a call"
    for k in mod.SOUND_KEYS:  # a run with nothing to do loads no model and leaves the keys alone
        os.environ.pop(k, None)
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()] if (out / "rows.jsonl").exists() else []
    return mod, rows


def text(p):  # the driver's own rule for a prompt file
    return Path(p).read_text().split("Generated video:", 1)[-1].strip()


def picture(p):
    return _hash(Image.open(p).convert("RGB").tobytes())


def voice(p):
    wave_, rate = decode_reference_audio(p)
    return _hash(wave_.tobytes()), rate


def check_request(call, paths, form, who):
    """The call's own arguments against the files: the prompt text, the reference list and each reference's bytes."""
    kinds, shape, _ = FORMS[form]
    assert call["prompt"] == text(paths["prompt"]) and call["prompt"], (who, "prompt")
    assert call["form"] == shape, (who, call["form"])  # the kinds, the anchors and their order
    refs = dict(zip(kinds, call["refs"]))
    assert refs[kinds[0]]["sha"] == picture(paths["first"]), (who, "first picture")  # `first` or `plain`
    if form == "fl":
        assert refs["last"]["sha"] == picture(paths["last"]), (who, "last picture")
    assert (refs["voice"]["sha"], refs["voice"]["rate"]) == voice(paths["voice"]), (who, "voice")
    assert not call["sound_keys"], (who, call["sound_keys"])


def check_clip(mod, call, row, job, calls_before, out):
    arm, seed, name = row["arm"], row["seed"], row["name"]
    pics, prompt, form = PLAN[arm]
    paths, what, kinds = mod.ARMS[arm]
    want = {"first": pics["first"], "last": pics["last"], "voice": pics["voice"], "prompt": prompt}
    assert {k: str(v) for k, v in paths.items()} == {k: str(v) for k, v in want.items()}, (arm, paths)  # ARMS is the plan
    assert list(kinds) == FORMS[form][0], (arm, kinds)
    assert name == f"flash-scene-{arm}-s{seed}" and call["seed"] == seed and call["tag"] == job == row["job"], name
    check_request(call, paths, form, name)
    assert row["references"] == FORMS[form][0] and row["request"] == what, (name, row["references"])
    assert [row["padded"], row["logical"]] == list(FORMS[form][2]), (name, row["padded"])  # this clip's own length
    for key in ("prompt", "first", "last", "voice"):
        assert row["inputs"][key] == {"path": str(paths[key]), "sha256": sha(paths[key])}, (name, key)
    assert row["swapped"] == [k for k in ("prompt", "voice", "first", "last") if str(paths[k]) != str(mod.J432[k])]
    assert row["prompt_sha256"] == _hash(call["prompt"].encode()) and row["prompt_chars"] == len(call["prompt"])
    assert row["forgot"] == ["_prompt_reuse", "_keyframe_reuse", "_reference_rows"]
    assert row["frames_sha256"] == sha(row["raw"]) and row["frames_same_as_job432"] is False
    assert row["noise_same_as_job432"] is (seed == 42 and form == "fl"), (name, row["noise"])
    assert seed != 42 or form != "pl" or row["noise"] == PLAIN_NOISE, (name, row["noise"])
    assert Path(row["raw"]).stat().st_size == FRAMES * 1152 * 1344 and row["raw"] == str(out / "frames" / f"{name}.yuv")
    assert row["wav"] == str(out / "sound" / f"{name}-raw.wav") and row["wav_sha256"] == sha(row["wav"]) and "wav_error" not in row
    with wave.open(row["wav"], "rb") as f:
        assert (f.getnchannels(), f.getframerate(), f.getnframes(), f.getsampwidth()) == (2, 32000, 3200, 2)
    assert (out / "lat" / name / "vae-latent.npy").exists() and (out / "lat" / name / "final-video.npy").exists()
    assert row["clip_s"] >= row["call_s"] and "out" not in row and "video" not in row
    assert row["calls_before"] == calls_before and (row["warm"] is not None) == (calls_before == 1), (name, row["calls_before"])
    assert row["keys"] == {k: None for k in mod.SOUND_KEYS}, (name, row["keys"])


def check_warm(mod, call, out, job):
    """The warm clip: job 432's request at seed 41 in its own form, with nothing of it kept on disk but its line."""
    assert call["seed"] == 41 == mod.WARM_SEED and call["tag"] == job
    assert {k: str(v) for k, v in mod.J432.items()} == {**{k: str(v) for k, v in HEDGEHOG.items()}, "prompt": str(P432)}
    check_request(call, mod.J432, "fl", "warm")
    lines = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    mine = [x for x in lines if x.get("job", job) == job and x["row"] == "warm"]
    assert len(mine) == 1 and mine[0]["references"] == ["first", "last", "voice"] and mine[0]["seed"] == 41, mine
    assert not [p for p in out.rglob("*") if "s41" in p.name or "warm" in p.name], "a file of the warm clip"


# The inputs tell the arms apart: three prompts, two scenes, first and last pictures differ; one voice in every arm.
assert len({text(p) for p in (P432, PMAN, P1785)}) == 3 and sha(HEDGEHOG["voice"]) == sha(MANS["voice"])
assert len({picture(p[k]) for p in (HEDGEHOG, MANS) for k in ("first", "last")}) == 4
assert {(str(PLAN[a][0]["first"]), str(PLAN[a][1])) for a in ("PM", "PHK", "PHM", "PMK")} == {
    (str(p["first"]), str(t)) for p in (HEDGEHOG, MANS) for t in (PMAN, P1785)
}  # the plain arms are the 2 x 2 of picture and one-speaker prompt

# Run 1: the job as it is sent: the warm clip, then the eight clips.
arms = [c.split(":")[0] for c in EVERY.split(",")]
mod, rows = run(EVERY, "dry1")
assert (OUT / "done").read_text() == "dry1\n" and not (OUT / "stopped").exists()
assert sorted(mod.ARMS) == sorted(PLAN) and mod.CLIPS == [(a, 42) for a in arms], mod.CLIPS
assert [r["name"] for r in rows] == [f"flash-scene-{a}-s42" for a in arms], [r["name"] for r in rows]
assert [c["seed"] for c in CALLS] == [41] + [42] * 8, [c["seed"] for c in CALLS]  # the warm clip first, then the clips
check_warm(mod, CALLS[0], OUT, "dry1")
for i, (call, row) in enumerate(zip(CALLS[1:], rows)):
    check_clip(mod, call, row, "dry1", i + 1, OUT)
assert [len(c["refs"]) for c in CALLS] == [3] * 5 + [2] * 4, [c["form"] for c in CALLS]
assert len({(c["prompt"], str(c["refs"])) for c in CALLS[1:]}) == 8  # eight arms, eight different requests
names = {r["name"] for r in rows}
assert {p.name for p in (OUT / "frames").iterdir()} == {f"{n}.yuv" for n in names}
assert {p.name for p in (OUT / "sound").iterdir()} == {f"{n}-raw.{e}" for n in names for e in ("wav", "npy")}
assert {p.name for p in (OUT / "lat").iterdir()} == names and {p.stem for p in OUT.glob("*.mp4")} <= names
results = [json.loads(x) for x in (OUT / "results.jsonl").read_text().splitlines()]
assert [x["row"] for x in results] == ["warm"] + ["clip"] * 8 and [x.get("name") for x in results[1:]] == [r["name"] for r in rows]
setup = [json.loads(x) for x in (OUT / "setup.jsonl").read_text().splitlines()]
assert len(setup) == 1 and setup[0]["clips"] == setup[0]["todo"] == [[a, 42] for a in arms] and sorted(setup[0]["inputs"]) == sorted(arms)
forms = {r["arm"]: r["references"] for r in rows}
print("run 1: warm clip (seed 41, job 432's request, first + last + voice), then 8 clips, each call got its arm's prompt,")
print("  pictures, voice and reference list:", json.dumps(forms))
by_bytes = {r["arm"]: [k for k in r["swapped"] if r["inputs"][k]["sha256"] != sha(mod.J432[k])] for r in rows}
odd = [a for a in arms if by_bytes[a] != {r["arm"]: r["swapped"] for r in rows}[a]]
print(f"  note: `swapped` compares paths, so it names the voice in {odd}; the voice file's bytes are job 432's in every arm")
if [r["name"] for r in rows if "mp4_error" in r]:
    print("  note: no MP4 here:", rows[0]["mp4_error"])

n = len(CALLS)
mod, rows = run(EVERY, "dry2")  # all on disk: no model, no call
assert len(CALLS) == n and len(rows) == 8 and (OUT / "done").read_text() == "all on disk\n"
mod, rows = run(EVERY + ",PM:43", "dry3")  # a resend with one more clip: a warm clip and that clip only
assert [c["seed"] for c in CALLS[n:]] == [41, 43] and len(rows) == 9 and rows[-1]["name"] == "flash-scene-PM-s43"
check_warm(mod, CALLS[n], OUT, "dry3")
check_clip(mod, CALLS[n + 1], rows[-1], "dry3", 1, OUT)
assert (OUT / "done").read_text() == "dry3\n" and [r["job"] for r in rows[:8]] == ["dry1"] * 8
n = len(CALLS)
mod, rows = run(EVERY + ",PM:43,J:43", "dry4", deadline=100)  # too little time for the warm clip: stops, no call
assert len(CALLS) == n and len(rows) == 9 and not (OUT / "done").exists()
assert (OUT / "stopped").read_text().startswith("OutOfTime"), (OUT / "stopped").read_text()
print("resume (nothing to do, one more clip) and too little time for the warm clip: as planned;", (OUT / "stopped").read_text().strip())

# A job that runs out of time after four clips, and its resend: the warm clip again, then the four plain clips.
mod, rows = run(EVERY, "dry5", out=OUT_B, late_after=4)
assert [c["seed"] for c in CALLS[n:]] == [41] + [42] * 4 and [r["arm"] for r in rows] == arms[:4] and not (OUT_B / "done").exists()
stopped = (OUT_B / "stopped").read_text()
assert stopped.startswith("OutOfTime") and "flash-scene-PM-s42" in stopped, stopped
n = len(CALLS)
mod, rows = run(EVERY, "dry6", out=OUT_B)
assert [c["seed"] for c in CALLS[n:]] == [41] + [42] * 4 and [len(c["refs"]) for c in CALLS[n:]] == [3, 2, 2, 2, 2]
assert [r["arm"] for r in rows] == arms and [r["job"] for r in rows] == ["dry5"] * 4 + ["dry6"] * 4
check_warm(mod, CALLS[n], OUT_B, "dry6")  # job 432's form, though the first clip after it is a plain one
for i, (call, row) in enumerate(zip(CALLS[n + 1 :], rows[4:])):
    check_clip(mod, call, row, "dry6", i + 1, OUT_B)
assert (OUT_B / "done").read_text() == "dry6\n" and not (OUT_B / "stopped").exists()
print("stop on the time limit after 4 clips, then the resend (warm clip + the 4 plain clips): as planned;", stopped.strip())
print("row keys:", " ".join(rows[-1]))
shutil.rmtree(OUT)
shutil.rmtree(OUT_B)
print("dry run passed: 8 clips of drive2086.py, each with its arm's prompt, pictures, voice and reference list")

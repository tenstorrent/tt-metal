"""Task 2089: a dry run of drive2089.py with no device and no model: the pipeline, its build and the tree's modules are
stand-ins, the request's files are the real ones (read only). It checks, on the arguments the pipeline call gets, that
every clip has its own arm's prompt, pictures and voice and its arm's reference list (start + last picture + voice, or
one plain picture + voice), that the kept encodes are empty at every call, the warm clip, the rows, the resume and the
stop on the time limit.

  python dry2089.py ../drive2089.py      (writes scratch/dry2089-out and dry2089-out-b and removes them)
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
OUT, OUT_B = HERE / "dry2089-out", HERE / "dry2089-out-b"
for d in (OUT, OUT_B):
    shutil.rmtree(d, ignore_errors=True)
FRAMES = 3
CALLS = []
EVERY = "J:42,K:42,W1:42,W2:42,W3:42,JW:42,W1:43,W1:44,W2:43,W2:44,W3:43,W3:44,JW:43,JW:44"  # the one job's clips, in its order

# The plan, written out here and not read from the driver: arm -> (pictures, prompt, voice, form).
FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")  # job 432's request (the hedgehog scene)
MAN = Path("/home/smarton/fasth3/data/flash-voice-authors/in/voice")  # the man scene
K = Path("/home/smarton/fasth3/data/t2082/in")  # task 1785's one-speaker prompt
HEDGEHOG = dict(first=FX / "anchor-first.png", last=FX / "anchor-last.png", voice=FX / "voice.wav")
MANS = dict(first=MAN / "first.png", last=MAN / "last.png", voice=MAN / "voice.wav")
P432, PMAN, P1785 = FX / "prompt-served.txt", MAN / "prompt.txt", K / "prompt-1785.txt"
WORDS = Path("/home/smarton/fasth3/data/t2089/in")  # the wording arms' prompt files
PLAN = {
    "J": (HEDGEHOG, P432, "fl"),
    "K": (HEDGEHOG, P1785, "fl"),
    "W1": (HEDGEHOG, WORDS / "prompt-W1.txt", "fl"),
    "W2": (HEDGEHOG, WORDS / "prompt-W2.txt", "fl"),
    "W3": (HEDGEHOG, WORDS / "prompt-W3.txt", "fl"),
    "JW": (HEDGEHOG, WORDS / "prompt-JW.txt", "fl"),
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
    for k in [k for k in os.environ if k.startswith("T2089_")]:
        del os.environ[k]
    os.environ.update(T2089_OUT=str(out), T2089_CLIPS=clips, T2089_FRAMES=str(FRAMES), T2089_JOB=tag, T2089_FLASH="none")
    spec = importlib.util.spec_from_file_location(f"drive2089_{tag}", DRV)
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
    mod.test_f2089(Mesh(), None)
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
    assert name == f"flash-word-{arm}-s{seed}" and call["seed"] == seed and call["tag"] == job == row["job"], name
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


# The inputs tell the arms apart: six prompts; each wording arm is its base with only the planned words changed.
T = {a: text(PLAN[a][1]) for a in PLAN}
assert len(set(T.values())) == 6
assert _hash(T["J"].encode()).startswith("f5588a0c87f7") and _hash(T["K"].encode()).startswith("9bd674c4bec1")  # jobs 432, 491
K_OLD = 'says clearly, in a calm voice: "The quick delivery'
J_OLD = 'and says cheerfully: "Welcome to Greenfield!'
WORD = {
    "W1": ("K", K_OLD, 'says clearly, in a calm voice, speaking with the voice of <Audio 1>: "The quick delivery'),
    "W2": ("K", K_OLD, 'says clearly, in an adult man\'s calm low voice: "The quick delivery'),
    "W3": ("K", K_OLD, 'says clearly, in an adult man\'s calm low voice, speaking with the voice of <Audio 1>: "The quick delivery'),
    "JW": ("J", J_OLD, 'and says cheerfully, in an adult man\'s calm low voice, speaking with the voice of <Audio 1>: "Welcome to Greenfield!'),
}
for arm, (base, old, new) in WORD.items():
    assert T[base].count(old) == 1 and T[arm] == T[base].replace(old, new) != T[base], arm
assert [T[a].count("<Audio 1>") for a in ("J", "K", "W1", "W2", "W3", "JW")] == [0, 0, 1, 0, 1, 1]
assert [T[a].count("adult man's calm low voice") for a in ("J", "K", "W1", "W2", "W3", "JW")] == [0, 0, 0, 1, 1, 1]

# Run 1: the job as it is sent: the warm clip, then the 14 clips.
clips = [(c.split(":")[0], int(c.split(":")[1])) for c in EVERY.split(",")]
mod, rows = run(EVERY, "dry1")
assert (OUT / "done").read_text() == "dry1\n" and not (OUT / "stopped").exists()
assert sorted(mod.ARMS) == sorted(PLAN) and mod.CLIPS == clips, mod.CLIPS
assert [r["name"] for r in rows] == [f"flash-word-{a}-s{s}" for a, s in clips], [r["name"] for r in rows]
assert [c["seed"] for c in CALLS] == [41] + [s for _, s in clips], [c["seed"] for c in CALLS]
check_warm(mod, CALLS[0], OUT, "dry1")
for i, (call, row) in enumerate(zip(CALLS[1:], rows)):
    check_clip(mod, call, row, "dry1", i + 1, OUT)
assert [len(c["refs"]) for c in CALLS] == [3] * 15, [c["form"] for c in CALLS]
assert len({c["prompt"] for c in CALLS[1:]}) == 6 and len({(c["prompt"], c["seed"]) for c in CALLS[1:]}) == 14
assert len({str(c["refs"]) for c in CALLS}) == 1  # job 432's pictures and voice in every call
assert [r["swapped"] for r in rows] == [[]] + [["prompt"]] * 13, [r["swapped"] for r in rows]
names = {r["name"] for r in rows}
assert {p.name for p in (OUT / "frames").iterdir()} == {f"{n}.yuv" for n in names}
assert {p.name for p in (OUT / "sound").iterdir()} == {f"{n}-raw.{e}" for n in names for e in ("wav", "npy")}
assert {p.name for p in (OUT / "lat").iterdir()} == names and {p.stem for p in OUT.glob("*.mp4")} <= names
results = [json.loads(x) for x in (OUT / "results.jsonl").read_text().splitlines()]
assert [x["row"] for x in results] == ["warm"] + ["clip"] * 14 and [x.get("name") for x in results[1:]] == [r["name"] for r in rows]
setup = [json.loads(x) for x in (OUT / "setup.jsonl").read_text().splitlines()]
assert len(setup) == 1 and setup[0]["clips"] == setup[0]["todo"] == [[a, s] for a, s in clips]
assert sorted(setup[0]["inputs"]) == sorted(PLAN)
print("run 1: warm clip (seed 41, job 432's request), then 14 clips; each call got its arm's prompt and job 432's pictures and voice")
if [r["name"] for r in rows if "mp4_error" in r]:
    print("  note: no MP4 here:", rows[0]["mp4_error"])

n = len(CALLS)
mod, rows = run(EVERY, "dry2")  # all on disk: no model, no call
assert len(CALLS) == n and len(rows) == 14 and (OUT / "done").read_text() == "all on disk\n"

# A job that runs out of time after four clips, and its resend: the warm clip again, then the other ten clips.
mod, rows = run(EVERY, "dry5", out=OUT_B, late_after=4)
assert [c["seed"] for c in CALLS[n:]] == [41] + [42] * 4 and [(r["arm"], r["seed"]) for r in rows] == clips[:4] and not (OUT_B / "done").exists()
stopped = (OUT_B / "stopped").read_text()
assert stopped.startswith("OutOfTime") and "flash-word-W3-s42" in stopped, stopped
n = len(CALLS)
mod, rows = run(EVERY, "dry6", out=OUT_B)
assert [c["seed"] for c in CALLS[n:]] == [41] + [s for _, s in clips[4:]]
assert [(r["arm"], r["seed"]) for r in rows] == clips and [r["job"] for r in rows] == ["dry5"] * 4 + ["dry6"] * 10
check_warm(mod, CALLS[n], OUT_B, "dry6")
for i, (call, row) in enumerate(zip(CALLS[n + 1 :], rows[4:])):
    check_clip(mod, call, row, "dry6", i + 1, OUT_B)
assert (OUT_B / "done").read_text() == "dry6\n" and not (OUT_B / "stopped").exists()
print("stop on the time limit after 4 clips, then the resend (warm clip + the other 10 clips): as planned;", stopped.strip())
shutil.rmtree(OUT)
shutil.rmtree(OUT_B)
print("dry run passed: 14 clips of drive2089.py, each with its arm's prompt and job 432's pictures, voice and reference list")

"""Task 2082: a dry run of driveF2082.py with no device and no model: the pipeline, its build and the tree's modules are
stand-ins, the request's files are the real ones (read only). It checks that every clip gets its own arm's prompt,
pictures and voice, that the kept encodes are empty at every call, the rows, the resume and the stop on the time limit.

  python dryF.py ../driveF2082.py      (writes scratch/dryF-out and removes it)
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

DRV = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent / "dryF-out"
shutil.rmtree(OUT, ignore_errors=True)
FRAMES = 3
CALLS = []


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class Ref:
    def __init__(self, image=None, anchor=None, audio=None, sample_rate=None):
        self.image, self.anchor, self.audio, self.sample_rate = image, anchor, audio, sample_rate


def decode_reference_audio(path):
    with wave.open(path, "rb") as f:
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
    padded, logical = 1, 1


def load(clips, tag):
    os.environ.update(T2082_OUT=str(OUT), T2082_CLIPS=clips, T2082_FRAMES=str(FRAMES), T2082_JOB=tag, T2082_FLASH="none")
    os.environ.pop("T2082_DEADLINE", None)
    spec = importlib.util.spec_from_file_location(f"driveF_{tag}", DRV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected, _ = mod._expected_noise()

    class Pipeline:
        last_seq_len = Seq()

        def __init__(self):
            self._prompt_reuse, self._keyframe_reuse, self._reference_rows = {}, {}, {}

        def __call__(self, prompt, on_event=None, references=None, num_frames=0, height=0, width=0, num_inference_steps=0, seed=0):
            assert not (self._prompt_reuse or self._keyframe_reuse or self._reference_rows), "a kept encode at the call"
            self._prompt_reuse["p"] = self._keyframe_reuse["k"] = self._reference_rows["r"] = 1
            assert [r.anchor for r in references] == ["first", "last", None] and references[2].audio is not None
            assert (num_frames, height, width, num_inference_steps) == (FRAMES, 768, 1344, 7)
            CALLS.append(
                {
                    "tag": tag,
                    "seed": seed,
                    "prompt": hashlib.sha256(prompt.encode()).hexdigest(),
                    "first": hashlib.sha256(references[0].image.tobytes()).hexdigest(),
                    "last": hashlib.sha256(references[1].image.tobytes()).hexdigest(),
                    "voice": hashlib.sha256(references[2].audio.tobytes()).hexdigest(),
                    "sound_keys": [k for k in mod.SOUND_KEYS if k in os.environ],
                }
            )
            mod._DRAWS.append(dict(expected) if seed == 42 else {"cond_anchor": "a", "video": "v", "audio": "s"})
            lat = np.full((2, 2), seed, dtype=np.float32)
            mod._LAT.update({"vae-latent": lat, "final-video": lat, "condition_rows": 0, "latent_frames_h_w": [1, 1, 1]})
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(clips, tag, deadline=None):
    mod = load(clips, tag)
    if deadline:
        mod.DEADLINE = time.time() + deadline
    mod.test_f2082(Mesh(), None)
    rows = [json.loads(x) for x in (OUT / "rows.jsonl").read_text().splitlines()] if (OUT / "rows.jsonl").exists() else []
    return mod, rows


every = "J:42,K:42,P:42,L:42,V:42,E:42,Kp:42,Kl:42,Ke:42,P:43"
mod, rows = run(every, "dry1")
assert (OUT / "done").exists() and not (OUT / "stopped").exists()
assert [r["name"] for r in rows] == [f"flash-swap-{c.replace(':', '-s')}" for c in every.split(",")], [r["name"] for r in rows]
assert len(CALLS) == 11 and CALLS[0]["seed"] == 41, [c["seed"] for c in CALLS]  # the warm clip, then ten clips
picture = lambda p: hashlib.sha256(__import__("PIL.Image").Image.open(p).convert("RGB").tobytes()).hexdigest()
voice = lambda p: hashlib.sha256(decode_reference_audio(str(p))[0].tobytes()).hexdigest()
text = lambda p: hashlib.sha256(Path(p).read_text().strip().encode()).hexdigest()
warm = CALLS[0]
for key, read in (("prompt", text), ("first", picture), ("last", picture), ("voice", voice)):
    assert warm[key] == read(mod.J432[key]), ("warm", key)
for call, row in zip(CALLS[1:], rows):
    paths = mod.ARMS[row["arm"]][0]
    assert call["seed"] == row["seed"] and not call["sound_keys"]
    for key, read in (("prompt", text), ("first", picture), ("last", picture), ("voice", voice)):
        assert call[key] == read(paths[key]), (row["name"], key)  # the call got this arm's own input
        assert row["inputs"][key] == {"path": str(paths[key]), "sha256": sha(paths[key])}, (row["name"], key)
    assert row["swapped"] == [k for k in ("prompt", "voice", "first", "last") if str(paths[k]) != str(mod.J432[k])]
    assert row["prompt_sha256"] == call["prompt"] and row["forgot"] == ["_prompt_reuse", "_keyframe_reuse", "_reference_rows"]
    assert row["frames_sha256"] == sha(row["raw"]) and row["frames_same_as_job432"] is False
    assert row["noise_same_as_job432"] is (row["seed"] == 42), (row["name"], row["noise"])
    assert Path(row["raw"]).stat().st_size == FRAMES * 1152 * 1344 and row["raw"].endswith(f"frames/{row['name']}.yuv")
    assert row["wav"].endswith(f"sound/{row['name']}-raw.wav") and row["wav_sha256"] == sha(row["wav"]) and "wav_error" not in row
    with wave.open(row["wav"], "rb") as f:
        assert (f.getnchannels(), f.getframerate(), f.getnframes(), f.getsampwidth()) == (2, 32000, 3200, 2)
    assert row["clip_s"] >= row["call_s"] and row["job"] == "dry1" and "out" not in row and "video" not in row
swaps = {r["arm"]: r["swapped"] for r in rows}
assert swaps["J"] == [] and swaps["P"] == ["prompt"] and swaps["L"] == ["voice"] and swaps["V"] == ["voice"], swaps
assert swaps["E"] == ["first", "last"] and swaps["K"] == ["prompt", "voice", "first", "last"], swaps
assert swaps["Kp"] == ["voice", "first", "last"] and swaps["Kl"] == ["prompt", "first", "last"] and swaps["Ke"] == ["prompt", "voice"], swaps
assert len({(c["prompt"], c["first"], c["last"], c["voice"]) for c in CALLS[1:10]}) == 9  # nine arms, nine different requests
print("run 1: 10 clips, each call got its arm's inputs; swapped:", json.dumps(swaps))

n = len(CALLS)
mod, rows = run(every, "dry2")  # all on disk: no model, no call
assert len(CALLS) == n and len(rows) == 10 and (OUT / "done").read_text() == "all on disk\n"
mod, rows = run(every + ",P:44", "dry3")  # a resend with one more clip: a warm clip and that clip only
assert [c["seed"] for c in CALLS[n:]] == [41, 44] and len(rows) == 11 and rows[-1]["name"] == "flash-swap-P-s44"
assert rows[-1]["job"] == "dry3" and (OUT / "done").read_text() == "dry3\n"
n = len(CALLS)
mod, rows = run(every + ",P:44,E:43", "dry4", deadline=100)  # too little time for the warm clip: stops, no call
assert len(CALLS) == n and len(rows) == 11 and not (OUT / "done").exists()
assert (OUT / "stopped").read_text().startswith("OutOfTime"), (OUT / "stopped").read_text()
print("resume, one more clip and the stop on the time limit: as planned;", (OUT / "stopped").read_text().strip())
print("row keys:", " ".join(rows[-1]))
shutil.rmtree(OUT)
print("dry run passed")

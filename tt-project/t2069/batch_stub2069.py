"""Stub run of the batch arm of drive2069.py: no device, a fake _render (9 small-time frames, a sine as sound)."""
import contextlib, json, os, sys, time, types
from pathlib import Path
import numpy as np

os.environ.update(T2069_OUT=sys.argv[1], T2069_BATCH="3", T2069_BUDGET="570", T2069_FRAMES="9")
sys.path.insert(0, "tt-project/t2069")
import drive2069 as d

ref_dir = Path(sys.argv[1]) / "ref"
ref_dir.mkdir(parents=True, exist_ok=True)
d.BATCH_REF = str(ref_dir)
d.BATCH_EST = {"control": 0.2, "full": 0.2}
d.BATCH_WARM = {"control": 0.2, "full": 0.2}


def fake(pipeline, prompt, refs, frames, seed, label=None, stop_at=None):
    t0 = time.time()
    time.sleep(0.2)
    rng = np.random.default_rng(seed)
    video = rng.integers(0, 255, (frames, d.HEIGHT * 3 // 2, d.WIDTH), dtype=np.uint8)
    t = np.arange(32000) / 32000
    audio = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)]).astype(np.float32) * 0.2
    out = types.SimpleNamespace(audio=audio, sampling_rate=32000)
    t1 = time.time()
    return {
        "out": out,
        "video": video,
        "call_s": round(t1 - t0, 3),
        "t0": t0,
        "t1": t1,
        "sections": {"denoising": [0.1], "vae": [0.05]},
        "step_gaps": [0.01, 0.02, 0.02],
        "forward_s": 0.02,
        "cache_misses": {},
        "noise": {"video": "x"},
        "settings": {"k": os.environ.get(d.C2S_KEY)},
        "host_state": {},
        "padded": None,
    }


d._render = fake
import hashlib

v = fake(None, None, None, 9, d.SEED)["video"]
(ref_dir / f"control-s{d.SEED}.json").write_text(json.dumps({"frames_sha256": hashlib.sha256(v.tobytes()).hexdigest()}))
state = {"calls": 0, "batch_n": 3}
ctx = {"driver": {"sha256": "stub"}}
for arm in ("control", "full"):
    d._batch_arm(None, arm, "p", None, ctx, state)
    row = json.loads(d._row_path(arm).read_text())
    print(
        arm,
        {
            k: row[k]
            for k in (
                "requests",
                "dev_s",
                "ready_s",
                "dev_per_clip_s",
                "ready_per_clip_s",
                "call_mean_s",
                "between_calls_s",
                "sections_mean_s",
                "export_mean_s",
                "sound_in_every_mp4",
                "distinct_frames",
                "first_request_same_frames_as_single_clip",
                "settings",
            )
        },
    )
print(sorted(p.name for p in (Path(sys.argv[1]) / "batch").iterdir())[:4])

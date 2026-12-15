"""Task 1932: task 1808's arm a2 (Flash, plain picture + voice) on the ltx-rt tip, on serving's device set.

Loads tt-project/t1808/drive1808.py as it is (the clip loop, the noise hook, the rows) and adds two things:
the serving worker's device parameters, and a wrapper around the denoise that keeps each kept seed's final
audio rows (host rows, condition rows first) with the start-noise hashes beside task 1808's record.
"""
import importlib.util
import inspect
import json
import os
import signal
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest

BASE_FILE = Path(os.environ["T1932_BASE"])
DUMP = Path(os.environ["T1932_DUMP"])
WANT_ENV = {"T1808_ARMS": "a2", "T1808_TASK": "ref2va", "MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}
for _k, _v in WANT_ENV.items():
    assert os.environ.get(_k) == _v, f"{_k} must be {_v} (arm a2 as task 1808 built it)"
assert "MINIMAX_H3_AUDIO_T_SHARD" not in os.environ, "Flash runs at its default: no reference voice split"

# task 1808, arm a2, results.jsonl on yyz2-d30u08 (/mnt/raid/smarton/fasth3-t1793/out/t1808/vpic/a2)
T1808_NOISE = {
    42: {"video": "86f4a49fd5b0211e64e8", "audio": "0373310fab9b8f55dd36", "sheet": "38047242dbec3c7ca41e",
         "cond_anchor": "d53b5df415da332cd106", "cond_rows": 1008},
    43: {"video": "bf2f6280ec4b79603aa1", "audio": "a3d9e75b37fc40c2b8be", "sheet": "de8379e9c5c341e5dc58",
         "cond_anchor": "956de5fff88f9f9f6318", "cond_rows": 1008},
    44: {"video": "66c38c4a09d805dbf693", "audio": "71125d391cae036e3e98", "sheet": "30eed65ee19fd9badf52",
         "cond_anchor": "bb5ae374fa28149218e0", "cond_rows": 1008},
}

_spec = importlib.util.spec_from_file_location("drive1808_base", BASE_FILE)
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)
assert d.SEEDS == [42, 43, 44] and d.ARMS == ["a2"], (d.SEEDS, d.ARMS)

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline  # noqa: E402
from models.tt_dit.utils.test import ring_params  # noqa: E402

_denoise0 = MiniMaxH3FlashPipeline._denoise
_SIG = inspect.signature(_denoise0)
CALLS = {}


def _save(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def _host_rows(t):
    return np.ascontiguousarray(t.detach().float().cpu().numpy())


def _denoise1932(self, *args, **kw):
    seed = d.NOW.get("seed")
    if seed not in T1808_NOISE or getattr(self, "_warming", False):
        return _denoise0(self, *args, **kw)
    out_dir = DUMP / f"s{seed}"
    rec = {"seed": seed, "errors": []}
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        CALLS[seed] = CALLS.get(seed, 0) + 1
        b = _SIG.bind(self, *args, **kw).arguments
        layout, video, audio = b["layout"], b["video_rows"], b["audio_rows"]
        cond_v, cond_a = int(layout.num_condition_video_rows), int(layout.num_condition_audio_rows)
        noise = {k: d.NOISE.get(k) for k in ("hooked", "video", "audio", "sheet", "cond_anchor", "cond_rows")}
        want = T1808_NOISE[seed]
        rec.update(
            call=CALLS[seed], cond_video_rows=cond_v, cond_audio_rows=cond_a,
            target_video_rows=int(video.shape[0]) - cond_v, target_audio_rows=int(audio.shape[0]) - cond_a,
            video_shape=list(video.shape), audio_shape=list(audio.shape),
            noise=noise, noise_t1808=want, noise_same_as_t1808=all(noise.get(k) == v for k, v in want.items()),
            start_sha20={"video": d._sha(video.float()), "audio": d._sha(audio.float()),
                         "audio_target": d._sha(audio[cond_a:].float())},
            reference_kinds=repr(b.get("reference_kinds")),
            audio_t_shard=repr(getattr(self, "_audio_t_shard", None)),
            pad_to_max=repr(getattr(self, "_reference_audio_pad_to_max_duration", None)),
        )
    except Exception:  # noqa: BLE001 - the clip goes on; the record then names the miss
        rec["errors"].append("before the denoise: " + traceback.format_exc(limit=3))
    out = _denoise0(self, *args, **kw)
    try:
        _save(out_dir / "final-audio.npy", _host_rows(out[1]))
        rec["final_audio_shape"] = list(out[1].shape)
        rec["final_audio_sha20"] = d._sha(out[1].float())
        rec["final_video_sha20"] = d._sha(out[0].float())
    except Exception:  # noqa: BLE001
        rec["errors"].append("after the denoise: " + traceback.format_exc(limit=3))
    try:
        tmp = out_dir / "meta.json.tmp"
        tmp.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        os.replace(tmp, out_dir / "meta.json")
        d.logger.info("T1932 DUMP " + json.dumps({k: rec.get(k) for k in (
            "seed", "call", "cond_audio_rows", "target_audio_rows", "noise_same_as_t1808", "final_audio_shape",
            "errors")}, default=str))
    except Exception:  # noqa: BLE001
        d.logger.warning("T1932 DUMP record failed: " + traceback.format_exc(limit=2))
    return out


MiniMaxH3FlashPipeline._denoise = _denoise1932

# The serving worker's device parameters: ring, the fabric's default 4352 B payload, l1_small_size 32768,
# a 640 MiB trace region (as tt-project/t1908/drive1908.py builds them for T1908_MESH=serving).
_MESHES = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")]


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t1932(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    d._run(mesh_device)

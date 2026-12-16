"""Task 1980 check B: the voice tests' clip (drive1966.py, unchanged) with the sound stages saved beside it.

Saved in T1949_ROOT per clip: the latents entering the audio decoder (lat-N.npy, (2, 32, T) fp32, denormalized), the
decoder's raw waveform as the clip used it (wav-served-N.npy), dec_in_proj's output on the device (proj-N.npy), a second
decode of the same latents the same way (wav-replay-N.npy: the kept trace), and after the export one decode of them with
the trace off (wav-untraced-sSEED.npy). stages.json names what was saved. Nothing is timed and no weight cache is
written: for old 10Eros the transformer's cached weights load as a cache hit or the job fails."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drive1966 as d  # noqa: E402

MODEL = os.environ["T1980_MODEL"]
assert MODEL in ("erosmax", "old10eros"), MODEL
if MODEL == "old10eros":  # serving's old Eros: one pass, 8 forwards, low-res pass off (h3.py OFF_ENV)
    d.ARMS["p1"] = (9, {d.K + "PROMPT_KEYFRAMES": "1", d.K + "LOWRES_STEPS": "0"})
    d.ARM_KEYS = sorted({k for _, env in d.ARMS.values() for k in env})
    load0 = d.pme.cache.load_model

    def load(tt_model, **kw):
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            raise RuntimeError(f"T1980: the cached weights of {sub} did not load as a cache hit: nothing converted")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        return load0(tt_model, **kw)

    d.pme.cache.load_model = load  # stays for the whole process

S = {"n": 0, "stages": []}
_watch0, _export0 = d._watch_decode, d._export


def _save(name, t):
    a = t.detach().float().cpu().numpy() if hasattr(t, "detach") else np.asarray(t, dtype=np.float32)
    np.save(d.ROOT / name, a)
    return list(a.shape)


def _note(row):
    S["stages"].append(row)
    (d.ROOT / "stages.json").write_text(json.dumps(S["stages"]))
    print(f"T1980 stage {json.dumps(row)}", flush=True)


def _watch(pipeline):
    inner = pipeline._decode_audio

    def decode(audio_decoder, *args, **kwargs):
        cap = {}

        def served(latents, **kw):
            wav = audio_decoder(latents, **kw)
            cap.update(lat=latents, wav=wav.detach().float().cpu().clone(), kw=dict(kw))
            return wav

        out = inner(served, *args, **kwargs)
        n, S["n"] = S["n"], S["n"] + 1
        row = {"n": n, "kw": {k: bool(v) for k, v in cap.get("kw", {}).items()}}
        try:
            lat = cap["lat"]
            row["lat"], row["lat_dtype"] = _save(f"lat-{n}.npy", lat), str(lat.dtype)
            row["wav_served"] = _save(f"wav-served-{n}.npy", cap["wav"])
            S.update(pipeline=pipeline, lat=lat, dec=audio_decoder)
            row["proj"] = _save(f"proj-{n}.npy", audio_decoder._project_latents_device(lat))
            with pipeline._audio_ccl_transient():
                again = audio_decoder(lat, **cap["kw"])
            row["wav_replay"] = _save(f"wav-replay-{n}.npy", again)
        except Exception as e:  # noqa: BLE001  the clip goes on without the extra stages
            row["error"] = f"{type(e).__name__}: {e}"[:400]
        _note(row)
        return out

    pipeline._decode_audio = decode
    return _watch0(pipeline)


def _export(result, arm, seed):
    out = _export0(result, arm, seed)
    p, lat, dec = S.get("pipeline"), S.get("lat"), S.get("dec")
    if p is None or lat is None or os.environ.get("T1980_UNTRACED") == "0":
        return out
    row = {"n": "untraced", "seed": seed}
    try:
        was = p.trace_audio
        p.trace_audio = False
        try:
            with p._audio_ccl_transient():
                wav = dec(lat, traced=False)
        finally:
            p.trace_audio = was
        row["wav_untraced"] = _save(f"wav-untraced-s{seed}.npy", wav)
    except Exception as e:  # noqa: BLE001  the clip and its stages are already saved
        row["error"] = f"{type(e).__name__}: {e}"[:400]
    _note(row)
    return out


d._watch_decode, d._export = _watch, _export
test_t1949 = d.test_t1949

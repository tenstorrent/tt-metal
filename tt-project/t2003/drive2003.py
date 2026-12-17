# t2003 driver: Flash sound per stage. Wraps tt-project/t1808/drive1808.py (same inputs, same start noise, arm a2 = the
# clip Steve heard) and keeps the audio latents after every forward, at each stage boundary, and decodes
# (a) the rows the pipeline hands the decoder and (b) the latents after the last forward of the last stage.
# Env: the T1808_* ones, T2003_FORWARDS (4 or 6), T2003_DIR (folder of drive1808.py). One clip (seed 42) after a warm clip.
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.environ["T2003_DIR"])
import drive1808 as d  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.utils.tensor import local_device_to_torch  # noqa: E402

d.SEEDS = [int(x) for x in os.environ.get("T2003_SEEDS", "42").split(",")]
LEAN = os.environ.get("T2003_LEAN") == "1"  # no per-forward hooks: the clip and its audio only
d.FORWARDS = int(os.environ["T2003_FORWARDS"])
REC = {}


def _on():
    return (not LEAN) and d.NOW.get("seed") == 42


def _dir():
    p = d.ROOT / f"s{d.NOW.get('seed', 42)}" / "lat"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _sha(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _save(name, t):
    np.save(_dir() / f"{name}.npy", t.detach().float().cpu().numpy())


def _flush():
    (_dir() / "stages.json").write_text(json.dumps(REC, indent=1, default=str))


def _reset():
    REC.clear()
    REC.update(events=[], calls=[], decodes=[])
    REC["last"] = None


_reset()
_seen = {"seed": None}
_cls = pf.MiniMaxH3FlashPipeline


def _fresh():
    if _seen["seed"] != d.NOW.get("seed"):
        _seen["seed"] = d.NOW.get("seed")
        _reset()


_o_denoise = _cls._denoise
_o_lowres = _cls._denoise_lowres
_o_refine = _cls._denoise_refine
_o_decode = _cls._decode_audio
if (
    os.environ.get("T2003_VOICE_PAD") == "1"
):  # arm: the base pipeline's voice encode (padded to 604 hops), not Flash's own-length one
    _cls._reference_audio_pad_to_max_duration = True


def _denoise(self, *a, **kw):
    _fresh()
    if not _on():
        return _o_denoise(self, *a, **kw)
    k = len(REC["calls"])
    rows_in = a[4]
    call = {
        "k": k,
        "sigmas": [round(float(x), 6) for x in getattr(a[5], "sigmas", [])] if hasattr(a[5], "sigmas") else None,
        "audio_sigmas": [round(float(x), 6) for x in getattr(a[6], "sigmas", [])] if hasattr(a[6], "sigmas") else None,
        "cond_audio_rows": None,
        "steps": [],
        "audio_in_sha": _sha(rows_in),
    }
    REC["calls"].append(call)
    REC["events"].append(f"denoise{k}")
    inner = kw.get("on_event")

    def ev(e):
        if type(e).__name__ == "DenoiseStep":
            lat = local_device_to_torch(self._tt_audio.value).reshape(-1, rows_in.shape[-1]).float().cpu()
            i = int(e.step)
            _save(f"denoise{k}-step{i}", lat)
            call["steps"].append({"step": i, "sigma": float(e.sigma), "sha": _sha(lat)})
            REC["last"] = (k, i, lat)
        if inner is not None:
            inner(e)

    kw = dict(kw, on_event=ev)
    out = _o_denoise(self, *a, **kw)
    _save(f"denoise{k}-out", out[1])
    call["out_sha"] = _sha(out[1])
    call["out_rows"] = int(out[1].shape[0])
    _flush()
    return out


def _lowres(self, *a, **kw):
    _fresh()
    out = _o_lowres(self, *a, **kw)
    if _on():
        _save(f"lowres-out", out[1])
        REC["events"].append(f"lowres-out sha {_sha(out[1])}")
        _flush()
    return out


def _refine(self, *a, **kw):
    _fresh()
    out = _o_refine(self, *a, **kw)
    if _on():
        _save("refine-out", out[1])
        REC["events"].append(f"refine-out sha {_sha(out[1])}")
        _flush()
    return out


_RAW = []
_o_limit = pf.limit_waveform


def _limit(wave, mode):
    _RAW.append(wave.detach().clone())  # the vocoder's float output before any limit or clamp
    return _o_limit(wave, mode)


pf.limit_waveform = _limit


def _decode(self, audio_decoder, rows, num_audio_latents, num_condition_audio_rows=0):
    _fresh()
    del _RAW[:]
    wave = _o_decode(self, audio_decoder, rows, num_audio_latents, num_condition_audio_rows)
    if os.environ.get("T2003_RAW") != "1" and not _on():
        return wave
    if os.environ.get("T2003_RAW") == "1":
        raw = _RAW[-1].float() if _RAW else None
        _save("dec-a-raw", raw if raw is not None else wave)
        REC["decodes"].append(
            {
                "raw_peak": None if raw is None else float(raw.abs().max()),
                "raw_n_over_1": None if raw is None else int((raw.abs() > 1.0).sum()),
                "raw_n_total": None if raw is None else int(raw.numel()),
                "out_peak": float(wave.float().abs().max()),
                "out_n_full_scale": int((wave.float().abs() >= 1.0).sum()),
                "out_equals_hard_clamp_of_raw": None
                if raw is None
                else bool(torch.equal(raw.clamp(-1, 1), wave.float())),
            }
        )
        _flush()
        return wave
    n = int(num_condition_audio_rows)
    _save("dec-a-rows", rows)
    _save("dec-a-wave", wave)
    row = {"cond_rows": n, "rows": list(rows.shape), "rows_sha": _sha(rows), "wave_sha": _sha(wave)}
    last = REC["last"]
    if last is not None:
        k, i, lat = last
        tgt = rows[n:]
        lat = lat[: tgt.shape[0]]
        row["last_call"], row["last_step"] = k, i
        row["returned_equals_last_step"] = bool(torch.equal(tgt.float(), lat.float()))
        row["max_abs_returned_minus_last_step"] = float((tgt.float() - lat.float()).abs().max())
        row["returned_equals_each_call_out"] = {str(c["k"]): c.get("out_sha") == _sha(rows) for c in REC["calls"]}
        rows_b = rows.clone()
        rows_b[n:] = lat.to(rows.dtype)
        wave_b = _o_decode(self, audio_decoder, rows_b, num_audio_latents, num_condition_audio_rows)
        _save("dec-b-wave", wave_b)
        row["b_wave_sha"] = _sha(wave_b)
        row["a_equals_b_bytes"] = bool(torch.equal(wave.float(), wave_b.float()))
        # does the sound move in each call's steps, and does a later call start from the earlier call's end
        row["calls_audio_moves"] = {str(c["k"]): len({s["sha"] for s in c["steps"]}) for c in REC["calls"]}
    # the vocoder's float output before its final clamp: same rows, untraced, ttnn.clamp as identity
    import ttnn as _ttnn

    _clamp, _tr = _ttnn.clamp, self.trace_audio
    try:
        _ttnn.clamp = lambda x, *a_, **k_: x
        self.trace_audio = False
        wave_raw = _o_decode(self, audio_decoder, rows, num_audio_latents, num_condition_audio_rows)
    finally:
        _ttnn.clamp, self.trace_audio = _clamp, _tr
    _save("dec-a-wave-noclamp", wave_raw)
    w = wave_raw.float()
    row["noclamp"] = {
        "peak": float(w.abs().max()),
        "n_over_1": int((w.abs() > 1.0).sum()),
        "n_total": int(w.numel()),
        "clamped_equals_traced": bool(torch.equal(w.clamp(-1.0, 1.0), wave.float())),
        "max_abs_diff_after_clamp": float((w.clamp(-1.0, 1.0) - wave.float()).abs().max()),
    }
    REC["decodes"].append(row)
    _flush()
    return wave


_cls._denoise = _denoise
_cls._denoise_lowres = _lowres
_cls._denoise_refine = _refine
_cls._decode_audio = _decode


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t2003(mesh_device):
    d._run(mesh_device)

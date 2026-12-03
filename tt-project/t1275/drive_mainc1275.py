# t1275 job C: a scripted copy of t1257/drive_main1257.py (make1275.py lists each change): tt-metal main at its own
# default load line (no bucket_denoise kwarg: the preset's dynamic length and FSDP). Below: 1257's text.
# t1257: one clip on tt-metal main: ex4, both pictures as plain references, LightX2V ref2v adapter,
# 4 forwards, 1344x768, 158 frames, seed 44, main's native noise draw. Run by runm1257.sh (one model load).
# Records no time figures. Writes no transformer or text-encoder leaf (it refuses instead).
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

E = os.environ.get
ROOT = Path(E("T1275_ROOT", "/tmp/t1275-collect"))
SHA = E("T1275_SHA", "")
JOB = E("T1275_JOB", "")
DEADLINE = float(E("T1275_DEADLINE", "0"))
FIRST, LAST, CASES, ADAPTER = E("T1275_FIRST", ""), E("T1275_LAST", ""), E("T1275_CASES", ""), E("T1275_ADAPTER", "")
OURS = {"condition": E("T1275_NOISE_COND", ""), "video": E("T1275_NOISE", ""), "audio": E("T1275_NOISE_AUDIO", "")}
NAME = "mainc-fp-d-s44"
SEED, FRAMES, WIDTH, HEIGHT, STEPS = 44, 158, 1344, 768, 5
ATTRS = (
    "task video_shift audio_shift coresident vae_residency_mode trace_denoise bucket_denoise dynamic_length "
    "encoder_dynamic_length agmm_mode trace_audio bucket_ladder vae_output_type dit_fsdp max_sequence_length "
    "transformer_subfolder lora_strength"
).split()


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _plain(v):
    return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)[:200]


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _host():
    mem = next((l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable")), "0")
    return {"load1": os.getloadavg()[0], "mem_available_gb": round(int(mem) / 1048576, 1)}


def _h16(x):
    return None if x is None else hashlib.sha256(x.float().numpy().tobytes()).hexdigest()[:16]


_orig_load_model = cache.load_model


def _load_model(
    tt_model,
    *,
    model_name,
    subfolder,
    parallel_config,
    mesh_shape,
    mesh_device,
    dtype="bf16",
    is_fsdp=False,
    get_torch_state_dict=None,
    create_cache=True,
):
    kw = dict(
        model_name=model_name,
        subfolder=subfolder,
        parallel_config=parallel_config,
        mesh_shape=mesh_shape,
        mesh_device=mesh_device,
        dtype=dtype,
        is_fsdp=is_fsdp,
        get_torch_state_dict=get_torch_state_dict,
        create_cache=create_cache,
    )
    kind = next((k for k in ("transformer", "text_encoder") if subfolder.startswith(k)), None)
    if kind is None or tt_model.is_loaded() or get_torch_state_dict is None or not create_cache:
        return _orig_load_model(tt_model, **kw)
    where = dict(kw)
    del where["get_torch_state_dict"], where["create_cache"]
    cache_dir = cache.model_cache_dir(required=False, **where)
    on_disk = cache_dir is not None and cache._cache_is_complete(cache_dir)
    if not on_disk and kind != "transformer":
        raise RuntimeError(f"T1275 main: no complete {kind} leaf at '{cache_dir}'; this job writes no large leaf")
    if not on_disk:  # main's default line asks for the FSDP leaf, which nobody has made: converted in memory, not written
        kw["create_cache"] = False
        logger.info(f"T1275 main: no leaf at '{cache_dir}': the {subfolder} weights are converted in memory, nothing written")
    out = _orig_load_model(tt_model, **kw)
    _append("prep.jsonl", {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": bool(on_disk)})
    return out


def _run(mesh_device):
    if (ROOT / f"{NAME}.mp4").exists():
        (ROOT / "done").write_text("all clips exist\n")
        return
    prompt = json.load(open(CASES))["ex4"]["video_prompt"]
    pics = [Image.open(p).convert("RGB") for p in (FIRST, LAST)]
    assert all(p.size == (WIDTH, HEIGHT) for p in pics), [p.size for p in pics]
    req = {}
    draw0 = pm.draw_request_latents
    cache.load_model = _load_model
    pipeline = None
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"),
            task="ref2va",
            dit_fsdp=None,
            vae_output_type="yuv420",
            warmup=False,
            lora_path=ADAPTER,
            lora_strength=1.0,
            video_shift=12.0,
            audio_shift=3.0,
            trace_audio=False,
        )
        setup = {
            "tree": SHA,
            "dit_weight_mode": pipeline._dit_weight_mode(),
            "attrs": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
            "switches": _switches(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
        }
        _append("setup.jsonl", setup)
        logger.info(f"T1275 main set-up: {json.dumps(setup)[:1500]}")

        def draw(*args, **kw):
            out = draw0(*args, **kw)
            if "noise" not in req:  # the request's own draw is the first one
                shapes = [list(s) for s in kw.get("condition_latent_shapes", ())]
                req["noise"] = {"condition": _h16(out[0]), "video": _h16(out[1]), "audio": _h16(out[2])}
                req["condition_shapes"] = shapes
            return out

        decode0 = pipeline._decode_video

        def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
            req["decode_geometry"] = [
                int(num_latent_frames),
                int(latent_height),
                int(latent_width),
                int(num_condition_video_rows),
            ]
            req["rows"] = rows.detach().cpu().float().numpy().copy()
            return decode0(
                vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
            )

        def on_event(ev):
            if type(ev).__name__ == "DenoiseStep":
                rec = {"step": int(ev.step), "total": int(ev.total), "sigma": _plain(getattr(ev, "sigma", None))}
                _append("progress.jsonl", rec)

        pipeline._decode_video = decode
        pm.draw_request_latents = draw
        if _left() < 40:
            raise OutOfTime(f"{_left():.0f} s left before the request")
        out = pipeline(
            prompt,
            seed=SEED,
            on_event=on_event,
            references=[MiniMaxH3Reference(image=p) for p in pics],
            num_inference_steps=STEPS,
            num_frames=FRAMES,
            height=HEIGHT,
            width=WIDTH,
        )
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        video = np.ascontiguousarray(video)
        wave = out.audio[0]
        noise = req.get("noise", {})
        rec = {
            "name": NAME,
            "seed": SEED,
            "num_frames": FRAMES,
            "size": [WIDTH, HEIGHT],
            "num_inference_steps": STEPS,
            "references": "ex4 first and last, plain",
            "fps": out.fps,
            "sampling_rate": out.sampling_rate,
            "video_format": out.video_format,
            "frames_shape": list(video.shape),
            "frames_dtype": str(video.dtype),
            "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
            "host": _host(),
            "noise": noise,
            "condition_shapes": req.get("condition_shapes"),
            "noise_same_as_ltx_rt": bool(noise) and all(noise.get(k) == OURS[k] for k in OURS),
            "decode_geometry": req.get("decode_geometry"),
        }
        video.tofile(ROOT / f"{NAME}.yuv.tmp")
        os.replace(ROOT / f"{NAME}.yuv.tmp", ROOT / f"{NAME}.yuv")
        w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
        np.save(ROOT / f"{NAME}.aud.tmp.npy", w)
        os.replace(ROOT / f"{NAME}.aud.tmp.npy", ROOT / f"{NAME}.aud.npy")
        rows = req.get("rows")
        if rows is not None:
            np.save(ROOT / f"{NAME}.rows.tmp.npy", rows)
            os.replace(ROOT / f"{NAME}.rows.tmp.npy", ROOT / f"{NAME}.rows.npy")
            rec["latent_shape"] = list(rows.shape)
            rec["latent_sha256"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16]
        export_video_audio_yuv(
            video, str(ROOT / f"{NAME}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate)
        )
        _append("results.jsonl", rec)
        (ROOT / f"{NAME}.json").write_text(json.dumps({"job": JOB, "tree": SHA, **rec}, indent=1) + "\n")
        os.replace(ROOT / f"{NAME}.tmp.mp4", ROOT / f"{NAME}.mp4")
        (ROOT / "done").write_text("all clips exist\n")
        logger.info(f"T1275 main clip done: noise {noise} same as ltx-rt {rec['noise_same_as_ltx_rt']}")
    finally:
        cache.load_model = _orig_load_model
        pm.draw_request_latents = draw0
        if pipeline is not None:
            pipeline.__dict__.pop("_decode_video", None)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1275c(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1275 main stopped: {type(e).__name__}: {e}")

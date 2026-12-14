# Task 1905: one ErosMax load (as served: comfy_pruned v1t, one pass, 8 dense forwards), 10 s 1344x768 first + last
# reference clips (ref2va) with or without a voice, on 2 seeds: the owl pictures with a prompt that has a man speak off
# screen, and the man's prompt with pictures of an empty room. No timing rows. Frame: tt-project/t1900/drive1900.py.
import hashlib
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import ttnn  # noqa: F401 (must load before the pipeline modules)
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1905_ROOT"])
MODEL = os.environ["T1905_MODEL"]
PLAN = json.loads(Path(os.environ["T1905_PLAN"]).read_text())
FORWARDS = int(os.environ["T1905_FORWARDS"])
ADAPTER = os.environ.get("T1905_ADAPTER", "")
DEADLINE = float(os.environ.get("T1905_DEADLINE", "0") or 0)
SHA = os.environ.get("T1905_SHA", "")
JOB = os.environ.get("T1905_JOB", "")
REQ = {k: str(v) for k, v in PLAN.get("request_env", {}).items()}
for _k in REQ:
    os.environ.pop(_k, None)
KEYS = (
    "H3_TRANSFORMER_LAYOUT",
    "H3_TRANSFORMER_FILE",
    "H3_SOL_ATTN",
    "H3_VAE_TILE_OVERLAP",
    "MINIMAX_H3_QKV_MM_FIDELITY",
    "MINIMAX_H3_AGMM_MODE",
    "MINIMAX_H3_FF_UP_MM_FIDELITY",
    "MINIMAX_H3_SDPA_MM_FIDELITY",
    "MINIMAX_H3_DYNAMIC_LENGTH",
    "MINIMAX_H3_LOWRES_STEPS",
    "LTX_TRACED",
)


class Stop(Exception):
    pass


def _no_leaf(tt_model, cache_dir, key):
    raise RuntimeError(f"t1905 writes no cache leaf: {cache_dir} is not on the box")


cache._publish_cache = _no_leaf


def _append(name, row):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(row) + "\n")


def _text(spec):
    parts = spec if isinstance(spec, list) else [spec]
    return " ".join(Path(p[1:]).read_text().strip() if p.startswith("@") else p for p in parts)


def _stop_asked():
    return (ROOT / "stop").exists()


def _fail(where, exc):
    text = f"{where}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    (ROOT / "error.txt").write_text(text)
    _append("results.jsonl", {"error": where, "type": type(exc).__name__, "text": str(exc)[:500], "job": JOB})
    (ROOT / "failed").write_text(where + "\n")
    logger.error(f"t1905 FAILED {text}")


def _serve_ladder(pipeline):
    # what serving does after its load: 2048-row steps between the tree's buckets (untraced denoise only)
    try:
        ladder, sp = pipeline.bucket_ladder, pipeline.sp_factor
        step = 2048
        if (
            pipeline.bucket_denoise
            and not pipeline.trace_denoise
            and not pipeline.dynamic_length
            and not step % (sp * 32)
        ):
            top = min(131072, ladder[-1])
            pipeline.bucket_ladder = tuple(
                sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step)))
            )
        return list(pipeline.bucket_ladder)
    except AttributeError as exc:
        logger.warning(f"t1905: the tree's ladder is kept ({exc})")
        return None


def _create(mesh_device):
    parts = weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae")
    common = dict(mesh_device=mesh_device, weights_dir=parts, task="ref2va", vae_output_type="yuv420", warmup=False)
    if MODEL == "erosmax":
        return pm.MiniMaxH3Pipeline.create_pipeline(**common)
    if MODEL == "lightx2v":
        return pt.MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=ADAPTER, lora_strength=1.0, dit_fsdp=False
        )
    raise ValueError(f"unknown model {MODEL}")


def _done_tags():
    tags = set()
    path = ROOT / "results.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("tag") and (ROOT / "clips" / f"{row['tag']}.mp4").exists():
                tags.add(row["tag"])
    return tags


def _run(mesh_device):
    (ROOT / "clips").mkdir(parents=True, exist_ok=True)
    for f in ("stop", "stopped", "done", "failed"):
        (ROOT / f).unlink(missing_ok=True)
    have = _done_tags()
    todo = [c for c in PLAN["clips"] if c["tag"] not in have]
    logger.info(f"t1905 {MODEL}: {len(have)} clips kept, {len(todo)} to render, job {JOB}")
    if not todo:
        (ROOT / "done").write_text("all clips\n")
        return
    try:
        # the box's venv has no torchaudio (job e1): a voice must already be at the audio VAE's 32 kHz
        for name in {c["voice"] for c in todo if c.get("voice")}:
            rate_in = int(decode_reference_audio(str(PLAN["voices"][name]))[1])
            if rate_in != 32000:
                raise RuntimeError(f"voice {name} is at {rate_in} Hz, not 32000: the tree would need torchaudio")
        pipeline = _create(mesh_device)
        # no audio trace without the tree's warm-up (as tt-project/t1886/orig/drive1856.py)
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
        ladder = _serve_ladder(pipeline)
    except Exception as exc:  # noqa: BLE001
        _fail("create_pipeline", exc)
        return
    logger.info(f"t1905 {MODEL}: pipeline up, ladder {ladder}")

    def on_event(ev):
        if type(ev).__name__ == "DenoiseStep" and (_stop_asked() or (DEADLINE and time.time() > DEADLINE + 10)):
            raise Stop()

    need = 150.0
    for n, clip in enumerate(todo):
        tag = clip["tag"]
        left = None if not DEADLINE else DEADLINE - time.time()
        if _stop_asked() or (left is not None and left < need):
            why = "asked to stop" if _stop_asked() else f"{left:.0f} s left, a clip needs {need:.0f}"
            (ROOT / "stopped").write_text(f"before clip {tag} ({n} of {len(todo)} done here): {why}\n")
            break
        ins = PLAN["sets"][clip["set"]]
        prompt = _text(ins["prompt"])
        voice = clip.get("voice")
        seed = int(clip["seed"])
        kw = dict(
            seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=243, height=768, width=1344
        )
        t0 = time.time()
        os.environ.update(REQ)
        try:
            pics = [Image.open(p).convert("RGB") for p in (ins["first"], ins["last"])]
            refs = [
                MiniMaxH3Reference(image=pics[0], anchor="first"),
                MiniMaxH3Reference(image=pics[1], anchor="last"),
            ]
            if voice:
                wave_, rate_in = decode_reference_audio(str(PLAN["voices"][voice]))
                refs.append(MiniMaxH3Reference(audio=wave_, sample_rate=rate_in))
            result = pipeline(prompt, references=refs, **kw)
        except Stop:
            for k in REQ:
                os.environ.pop(k, None)
            (ROOT / "stopped").write_text(f"in clip {tag} ({n} of {len(todo)} done here): out of time\n")
            break
        except Exception as exc:  # noqa: BLE001
            for k in REQ:
                os.environ.pop(k, None)
            _fail(f"pipeline call, clip {tag}", exc)
            return
        for k in REQ:
            os.environ.pop(k, None)
        try:
            frames = np.ascontiguousarray(np.asarray(result.video))
            audio, rate = result.audio, int(result.sampling_rate)
            part = ROOT / "clips" / f"{tag}.part.mp4"
            export_video_audio_yuv(frames, str(part), fps=24, audio=Audio(waveform=audio[0], sampling_rate=rate))
            a = audio[0]
            a = a.detach().cpu().float().numpy() if hasattr(a, "detach") else np.asarray(a, dtype=np.float32)
            np.save(ROOT / "clips" / f"{tag}.npy", a)
            seq = pipeline.last_seq_len
            seq = [int(seq.logical), int(seq.padded)]
        except Exception as exc:  # noqa: BLE001
            _fail(f"export, clip {tag}", exc)
            return
        os.replace(part, ROOT / "clips" / f"{tag}.mp4")
        row = {
            "tag": tag,
            "model": MODEL,
            "set": clip["set"],
            "seed": seed,
            "voice": voice,
            "forwards": FORWARDS,
            "seq": seq,
            "frames": list(frames.shape) if frames.ndim else None,
            "audio_shape": list(a.shape),
            "audio_rate": rate,
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:12],
            "sha": hashlib.blake2b(frames.tobytes(), digest_size=10).hexdigest(),
            "keys": {k: os.environ.get(k) for k in KEYS} | REQ,
            "adapter": Path(ADAPTER).name if ADAPTER else None,
            "tree": SHA,
            "job": JOB,
        }
        _append("results.jsonl", row)
        need = (time.time() - t0) * 1.3 + 15
        logger.info(f"t1905 clip {tag} written, seq {seq}")
    else:
        (ROOT / "done").write_text("all clips\n")


@pytest.mark.parametrize(
    ("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"]
)
def test_t1905(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    _run(mesh_device)

"""Task 1812 device check: bytes and seconds of the decode bundle and the keyframe keep, on the head to be pushed.

Driver only (never on the push branch). One pytest process per model (T1812_MODEL=flash|lightx2v):
- clips at 1344x768, 243 frames, 4 forwards, seed 44, the ex4 prompt and pictures;
- the latents of a clip are taken at `vae._decode`, then decoded again by three classes on the same VAE object:
  base (the VAE file of e0173af8d3b3, loaded beside), fold (head with the frame skip undone: all 28 frames read,
  the host keeps 22) and head. First decode of each arm is not timed. sha256 of the planar frames per decode.
- keyframe keep: the first+last clip with MINIMAX_H3_KEYFRAME_REUSE=0 against the same clip with the key unset.
- prompt: the `encoder` section on a new prompt against a repeated one.
Rows go to $T1812_OUT/results.jsonl as they come; `done` marks the whole plan, `stopped` a stop on time.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.models.vae.minimax_h3 import vae_minimax_h3 as head
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T1812_OUT"])
DEADLINE = float(os.environ["T1812_DEADLINE"])
STOP = Path(os.environ["T1812_STOP"])
MODEL = os.environ["T1812_MODEL"]
KEY = "MINIMAX_H3_KEYFRAME_REUSE"
REQUEST = dict(num_frames=243, height=768, width=1344, num_inference_steps=5)
P1 = json.loads(Path(os.environ["T1812_CASES"]).read_text())["ex4"]["video_prompt"]
P2 = (
    "A small hedgehog walks slowly between rows of potted herbs in a garden center on a bright morning. "
    "The camera stays still at ground level. Leaves move a little in the breeze and a watering can drips."
)
P3 = (
    "A red fox trots across a snowy field at dusk, stops, turns its head toward the camera and breathes out a "
    "small cloud. The camera stays still. Snow falls lightly and the wind hums."
)
START = time.time()


def _base_module():
    name = "models.tt_dit.models.vae.minimax_h3.vae_minimax_h3_base"
    spec = importlib.util.spec_from_file_location(name, os.environ["T1812_BASE"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BASE = _base_module()


class _FoldOnly(head.MiniMaxH3Vae):
    """Head without the frame skip: the strips read all frames, the host keeps the ones the assembly takes."""

    def _decode_clips_device_stitched(self, chunk_latents, output_type="float", on_clip=None, kept_frames=None):
        if kept_frames is None or on_clip is None:
            return super()._decode_clips_device_stitched(chunk_latents, output_type, on_clip, kept_frames)

        def keep(clip):
            if not (isinstance(clip, np.ndarray) and clip.ndim == 3):
                raise TypeError(f"fold arm: clip {type(clip).__name__} {getattr(clip, 'shape', None)}")
            on_clip(np.concatenate([clip[start:stop] for start, stop in kept_frames]))

        return super()._decode_clips_device_stitched(chunk_latents, output_type, keep, None)


ARMS = {"base": BASE.MiniMaxH3Vae, "fold": _FoldOnly, "head": head.MiniMaxH3Vae}


def _row(**rec):
    rec["at"] = round(time.time() - START, 1)
    rec["load1"] = round(os.getloadavg()[0], 1)
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    logger.info(f"T1812 row {json.dumps(rec)[:600]}")


def _room(estimate):
    return not STOP.exists() and time.time() + estimate < DEADLINE


def _sha(frames):
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _profile(vae):
    p = getattr(vae, "last_decode_profile", None) or {}
    return {k: round(float(v), 4) for k, v in p.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def _clip(pipeline, vae, name, prompt, pics, cap=None):
    marks, steps = {}, []
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = round(time.perf_counter() - t, 3)
        if kind == "DenoiseStep":
            steps.append(now)
        elif hasattr(ev, "name"):
            marks[f"{ev.name}:{'start' if kind == 'SectionStart' else 'end'}"] = now

    if cap is not None:

        def spy(z, *a, **k):
            cap["z"] = z.detach().clone() if hasattr(z, "detach") else z
            cap["args"] = [repr(x)[:40] for x in a] + sorted(k)
            return type(vae)._decode(vae, z, *a, **k)

        vae._decode = spy
    try:
        out = pipeline(prompt, seed=44, on_event=on_event, **pics, **REQUEST)
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        video = np.ascontiguousarray(video)
    finally:
        if cap is not None:
            del vae._decode
    wall = time.perf_counter() - t
    names = sorted({m.split(":")[0] for m in marks})
    sections = {
        n: round(marks[f"{n}:end"] - marks[f"{n}:start"], 3)
        for n in names
        if f"{n}:end" in marks and f"{n}:start" in marks
    }
    _row(
        step=name,
        wall=round(wall, 3),
        sections=sections,
        marks=marks,
        steps=steps,
        sha=_sha(video),
        shape=list(video.shape),
        key=os.environ.get(KEY, "unset"),
        vae=type(vae).__module__.rsplit(".", 1)[-1],
        decode=_profile(vae),
        z=list(cap["z"].shape) if cap and "z" in cap else None,
        z_args=cap.get("args") if cap else None,
    )
    return out, video


def _arms(vae, z, tag, timed, arms):
    own, frames = vae.__class__, {}
    try:
        for arm in arms:
            vae.__class__ = ARMS[arm]
            for i in range(timed + 1):
                if not _room(25 if i == 0 else 8):
                    return frames
                try:
                    if hasattr(vae, "reserve_decode_output"):
                        vae.reserve_decode_output(*z.shape[2:])
                        time.sleep(1.0)
                    t = time.perf_counter()
                    out = vae.decode(z, output_type="yuv420")
                    wall = time.perf_counter() - t
                    out = np.ascontiguousarray(out)
                    _row(
                        step=f"decode:{tag}:{arm}",
                        i=i,
                        timed=i > 0,
                        wall=round(wall, 4),
                        sha=_sha(out),
                        shape=list(out.shape),
                        decode=_profile(vae),
                    )
                    frames[arm] = out
                except Exception as e:  # noqa: BLE001 - an arm that fails is a row, the other arms still run
                    logger.exception(f"T1812 decode arm {arm} failed")
                    _row(step=f"decode:{tag}:{arm}", i=i, error=f"{type(e).__name__}: {e}"[:600])
                    break
    finally:
        vae.__class__ = own
    return frames


def _exports(frames, out, tag, names):
    wave = out.audio[0]
    for name in names:
        arm = name.split("-")[0]
        if arm not in frames or not _room(20):
            continue
        path = OUT / f"{tag}-{name}.mp4"
        t = time.perf_counter()
        export_video_audio_yuv(
            frames[arm], str(path), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate)
        )
        _row(
            step=f"export:{tag}:{name}",
            wall=round(time.perf_counter() - t, 3),
            file_sha=_file_sha(path),
            bytes=path.stat().st_size,
            frames_sha=_sha(frames[arm]),
        )


def _run(mesh_device):
    OUT.mkdir(parents=True, exist_ok=True)
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    t = time.perf_counter()
    if MODEL == "lightx2v":
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=os.environ["T1812_LIGHT"], lora_strength=1.0
        )
    else:
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=os.environ["MINIMAX_H3_FLASH_PATH"])
    vae = pipeline._vae
    _row(
        step="build",
        wall=round(time.perf_counter() - t, 1),
        model=MODEL,
        vae=f"{type(vae).__module__}.{type(vae).__name__}",
        tree=os.environ.get("T1812_SHA"),
    )
    assert type(vae) is head.MiniMaxH3Vae, type(vae)
    pics = dict(
        image=Image.open(os.environ["T1812_FIRST"]).convert("RGB"),
        last_image=Image.open(os.environ["T1812_LAST"]).convert("RGB"),
    )

    def clip(name, prompt, kind, estimate, cap=None):
        if not _room(estimate):
            raise TimeoutError(name)
        return _clip(pipeline, vae, name, prompt, pics if kind == "fl" else {}, cap)

    cap = {}
    try:
        if MODEL == "flash":
            os.environ[KEY] = "0"
            try:
                clip("fl-fresh-cold", P1, "fl", 150)
            except TimeoutError:
                raise
            except (
                Exception
            ) as e:  # noqa: BLE001 - the head decode failing in the clip is a finding; the rest runs on base
                logger.exception("T1812 first clip failed on the head VAE")
                _row(step="fl-fresh-cold", error=f"{type(e).__name__}: {e}"[:600], next="clips on the base VAE class")
                vae.__class__ = BASE.MiniMaxH3Vae
                clip("fl-fresh-cold-base", P1, "fl", 150)
            clip("fl-fresh", P1, "fl", 45)
            os.environ.pop(KEY)
            clip("fl-miss", P1, "fl", 45)
            out, _ = clip("fl-hit", P1, "fl", 45, cap)
            clips_class, vae.__class__ = vae.__class__, head.MiniMaxH3Vae
            frames = _arms(vae, cap["z"], "fl", 3, ("base", "fold", "head"))
            _exports(frames, out, "fl", ("base-a", "base-b", "head-a"))
            vae.__class__ = clips_class
            clip("fl-hit-newprompt", P2, "fl", 45)
            clip("fl-hit-2", P1, "fl", 45)
            clip("t-cold", P1, "t", 120)
            out, _ = clip("t-warm", P1, "t", 45, cap)
            clip("t-newprompt", P3, "t", 45)
            vae.__class__ = head.MiniMaxH3Vae
            frames = _arms(vae, cap["z"], "t", 2, ("base", "head"))
            _exports(frames, out, "t", ("base-a", "head-a"))
            frames = _arms(vae, cap["z"], "t2", 2, ("head", "base"))
        else:
            clip("l-fl-cold", P1, "fl", 150)
            out, _ = clip("l-fl-hit", P1, "fl", 45, cap)
            frames = _arms(vae, cap["z"], "lfl", 3, ("base", "fold", "head"))
            _exports(frames, out, "lfl", ("base-a", "head-a"))
            clip("l-fl-hit-newprompt", P2, "fl", 45)
        if _room(0):
            (OUT / "done").write_text("plan done\n")
        else:
            (OUT / "stopped").write_text("out of time inside the last step\n")
    except TimeoutError as e:
        _row(step="stopped", before=str(e))
        (OUT / "stopped").write_text(f"no room for {e}\n")
    finally:
        vae.__class__ = head.MiniMaxH3Vae
        if getattr(vae, "_host_planes", None):
            vae._host_planes.clear()


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1812(mesh_device):
    _run(mesh_device)

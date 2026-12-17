"""Task 2075: the H3 picture decoder alone on kept picture latents (no render, no transformer).

Arms (T2075_ARMS, comma list), each one decode of a latent file already on disk:
  v6-asrun     v6's latents (first + last + voice, task 1870) decoded as job 432 ran: yuv420 on the device,
               tile overlap 64 (the constructor default), attention at HiFi4, strips exchange, join beside the decode
  t6-asrun     t6's latents (the twin without the voice: first + last pictures, fl2va_bf16, same job chain as v6),
               same decoder and settings
  au-asrun     the authors' no-voice latents (CPU run, 32 latent frames) through the same decoder and settings
  v6-ov32      v6, tile overlap 32
  v6-hifi4     v6, every decoder matmul at HiFi4
  v6-gather    v6, stitch exchange gather
  v6-neighbor  v6, stitch exchange neighbor
  v6-shift1    v6 with the start moved by one latent (latents 1..67): out of the model's layout, a diagnostic only:
               does the 17-frame step follow the chunk grid or the latents?
  v6-float     v6 through the float path: tiles read back, blended and joined on the host (a VAE built for it)
The raw 28-frame clips are kept before the host join (asrun, ov32) so the joins can be redone on the host.
One json per finished arm; a job sent again skips them.
"""
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.vae.minimax_h3 import vae_minimax_h3 as vmod
from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.minimax_h3.conditioning import MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES

OUT = Path(os.environ["T2075_OUT"])
ARMS = [a for a in os.environ["T2075_ARMS"].split(",") if a]
DEADLINE = float(os.environ["T2075_DEADLINE"])
JOB = os.environ.get("T2075_JOB", "nojob")
MP = os.environ["MINIMAX_H3_MODEL_PATH"]
V6 = "/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/vae-latent.npy"
T6 = "/home/smarton/fasth3/data/flash-fl-voice-packet/t6/dump/vae-latent.npy"
AU = "/home/smarton/fasth3/data/flash-authors-ref/relay/ref-fl-s42-f4/final-latents.pt"
REGIONS = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}  # x0, x1, y0, y1
MARGIN = 24
_MESHES = GALAXY_MESHES[:1]


def _say(text):
    print("T2075 " + text, flush=True)


def _left():
    return DEADLINE - time.time()


def _stop():
    return (OUT / "stop").exists() or _left() < 25


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _decode_stage_state(weights_dir):  # test_performance_vae_minimax_h3.py: the decoder-side tensors only
    from safetensors.torch import load_file

    index_path = os.path.join(weights_dir, "diffusion_pytorch_model.safetensors.index.json")
    if not os.path.isfile(index_path):
        full = load_file(os.path.join(weights_dir, "diffusion_pytorch_model.safetensors"))
        return {k: v for k, v in full.items() if k.startswith(("decoder.", "post_quant_conv."))}
    weight_map = json.loads(open(index_path).read())["weight_map"]
    wanted = {k: f for k, f in weight_map.items() if k.startswith(("decoder.", "post_quant_conv."))}
    state = {}
    for shard in sorted(set(wanted.values())):
        loaded = load_file(os.path.join(weights_dir, shard))
        state.update({k: loaded[k] for k in wanted if k in loaded})
    return state


def _latents(name):
    if name == "au":
        z = torch.load(AU, map_location="cpu", weights_only=False).float()
        path = AU
    else:
        path = {"v6": V6, "t6": T6}[name]
        z = torch.from_numpy(np.load(path)).float()
    return z, {"latents": path, "latents_sha256": _sha(z.numpy()), "latents_shape": list(z.shape)}


def _build(mesh_device, yuv):
    cfg = MiniMaxH3VaeConfig.from_pretrained(f"{MP}/vae")
    t0 = time.time()
    vae = MiniMaxH3Vae(
        cfg,
        task="t2va",
        mesh_device=mesh_device,
        ccl_manager=CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Ring),
        dtype=ttnn.float32,
        device_stitch=yuv,
        pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD) if yuv else None,
        pixel_norm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
        waves_per_device=2,
        assemble_beside_decode=True,
        decode_tile_overlap=None,
        decoder_matmul_fidelity="attn",
    )
    vae.load_state(_decode_stage_state(f"{MP}/vae"))
    _say(f"BUILD yuv={yuv} {time.time() - t0:.1f} s, left {_left():.0f} s")
    return vae


def _decode_keeping_clips(vae, z, keep_raw):
    raw = []
    inner = vae._decode_clips_device_stitched

    def wrapped(chunk_latents, output_type="float", on_clip=None):
        def keep(clip):
            if keep_raw and isinstance(clip, np.ndarray):
                raw.append(np.array(clip, copy=True))  # at once: the host buffers are reused
            if on_clip is not None:
                on_clip(clip)

        return inner(chunk_latents, output_type, keep)

    vae._decode_clips_device_stitched = wrapped
    try:
        out = vae.decode(z, output_type="yuv420")
    finally:
        del vae._decode_clips_device_stitched
    return np.asarray(out), raw


def _yuv_arm(vae, arm):
    src, what = arm.split("-", 1)
    z, row = _latents(src)
    overlap, fidelity, exchange = None, "attn", "strips"
    if what == "ov32":
        overlap = 32
    elif what == "hifi4":
        fidelity = ttnn.MathFidelity.HiFi4
    elif what in ("gather", "neighbor"):
        exchange = what
    elif what == "shift1":
        z = z[:, :, 1:68].contiguous()
    elif what != "asrun":
        raise ValueError(arm)
    vae.set_decode_tile_overlap(overlap)
    vae.decoder.set_matmul_fidelity(fidelity)
    vae.stitch_exchange = exchange
    keep_raw = what in ("asrun", "ov32")
    try:
        if what != "asrun":  # a setting's own programs are built on a short decode first
            vae.decode(z[:, :, :7].contiguous(), output_type="yuv420")
        t0 = time.time()
        out, raw = _decode_keeping_clips(vae, z, keep_raw)
        took = time.time() - t0
    finally:
        vae.set_decode_tile_overlap(None)
        vae.decoder.set_matmul_fidelity("attn")
        vae.stitch_exchange = "strips"
    out.tofile(OUT / f"{arm}.yuv")
    row.update(
        arm=arm,
        output="yuv420",
        tile_overlap=overlap or 64,
        decoder_fidelity=str(fidelity),
        stitch_exchange=exchange,
        latent_frames=int(z.shape[2]),
        shape=list(out.shape),
        yuv_sha256=_sha(out),
        decode_wall_s=round(took, 2),
        job=JOB,
    )
    if raw:
        clips = np.stack(raw)
        np.save(OUT / f"{arm}-clips.npy", clips)
        row.update(clips_shape=list(clips.shape), clips_sha256=_sha(clips))
    return row


def _crop(t, box):  # (..., H, W) with a margin
    x0, x1, y0, y1 = box
    return t[..., max(0, y0 - MARGIN) : y1 + MARGIN, max(0, x0 - MARGIN) : x1 + MARGIN]


def _float_arm(vae, arm):
    z, row = _latents("v6")
    kept = {}
    orig = vmod.assemble_clip_parts

    def capture(parts, *a, **k):
        try:
            for j, part in enumerate(parts):  # (kept part, overlap tail) per clip; the last is (tail, None)
                for name, box in REGIONS.items():
                    kept[f"head{j:02d}_{name}"] = _crop(part[0], box).float().numpy().astype(np.float16)
                    if part[1] is not None:
                        kept[f"tail{j:02d}_{name}"] = _crop(part[1], box).float().numpy().astype(np.float16)
        except Exception as e:  # the parts' layout is not what this expects: the arm's output still counts
            kept.clear()
            _say(f"FLOAT parts not kept: {type(e).__name__}: {str(e)[:200]}")
        return orig(parts, *a, **k)

    vmod.assemble_clip_parts = capture
    try:
        vae.decode(z[:, :, :7].contiguous(), output_type="float")
        t0 = time.time()
        out = vae.decode(z, output_type="float")
        took = time.time() - t0
    finally:
        vmod.assemble_clip_parts = orig
    out = out.float()  # (1, 3, T, H, W), ImageNet-normalised RGB
    mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN).view(1, 3, 1, 1, 1)
    std = torch.tensor(MINIMAX_H3_PIXEL_STD).view(1, 3, 1, 1, 1)
    frames, h, w = out.shape[2], out.shape[3], out.shape[4]
    yuv = np.full((frames, h * 3 // 2, w), 128, np.uint8)  # luma only (BT.601 limited range), grey chroma
    for i in range(0, frames, 16):
        rgb = (out[:, :, i : i + 16] * std + mean).clamp(0, 1)[0]
        y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        yuv[i : i + 16, :h] = torch.round(16 + 219 * y).to(torch.uint8).numpy()
    yuv.tofile(OUT / f"{arm}.yuv")
    for name, box in REGIONS.items():
        kept[f"box_{name}"] = np.array(box)
        kept[f"out_{name}"] = _crop(out, box)[0].numpy().astype(np.float16)
    np.savez(OUT / f"{arm}-regions.npz", **kept)
    row.update(
        arm=arm,
        output="float, tiles blended and clips joined on the host; yuv file: luma only, grey chroma",
        tile_overlap=64,
        decoder_fidelity="attn",
        latent_frames=int(z.shape[2]),
        shape=list(out.shape),
        yuv_sha256=_sha(yuv),
        parts_kept=sum(1 for k in kept if k.startswith(("head", "tail"))),
        decode_wall_s=round(took, 2),
        job=JOB,
    )
    return row


@pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
def test_t2075(mesh_device):
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [a for a in ARMS if not (OUT / f"{a}.json").exists()]
    _say(f"START job {JOB} arms {ARMS} todo {todo} left {_left():.0f} s")
    vae, built = None, None
    for arm in todo:
        if _stop():
            _say(f"STOP before {arm}, left {_left():.0f} s")
            break
        yuv = arm != "v6-float"
        try:
            if built != yuv:
                vae = None
                gc.collect()
                vae = _build(mesh_device, yuv)
                built = yuv
                if yuv:
                    warm, _ = _latents("v6")
                    t0 = time.time()
                    vae.decode(warm[:, :, :7].contiguous(), output_type="yuv420")
                    _say(f"WARM {time.time() - t0:.1f} s, left {_left():.0f} s")
            row = _yuv_arm(vae, arm) if yuv else _float_arm(vae, arm)
        except Exception as e:
            logger.exception(f"arm {arm} failed")
            row = {"arm": arm, "failed": f"{type(e).__name__}: {str(e)[:600]}", "job": JOB}
            (OUT / f"{arm}.failed.json").write_text(json.dumps(row) + "\n")
            _say("ARMFAIL " + json.dumps(row))
            if arm.endswith("asrun") or not yuv:
                raise
            continue
        (OUT / f"{arm}.json").write_text(json.dumps(row) + "\n")
        _say("ROW " + json.dumps(row))
    left = [a for a in ARMS if not (OUT / f"{a}.json").exists() and not (OUT / f"{a}.failed.json").exists()]
    if not left:
        (OUT / "done").write_text(f"{JOB}\n")
    _say(f"END left {left}")

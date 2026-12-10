"""CPU-only packed-length check of a ref2va request, through the tree's own functions.

No device, no weights: tokenizer + image/video processor only. The VAE encoders are stubbed with
zero moments of the shape contract (17n+5 frames -> 5n+2 latent frames, 16x spatial; audio 800-sample hop).
"""
import math
import os
import sys
import types

import numpy as np
import torch

torch.set_num_threads(4)
os.environ.setdefault("MINIMAX_H3_REFERENCE_RESIZE_THREADS", "4")

from models.tt_dit.pipelines.minimax_h3 import packing_ref2va as pr
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames, video_latent_num_frames
from models.tt_dit.pipelines.minimax_h3.references import encode_references, prepare_references

MODEL = "/home/smarton/models/minimax-h3"
RATIO = 16  # vae spatial_downsample_factors 2*2*2*2
PATCH = (1, 2, 2)
RATE = 32000  # audio_vae sampling_rate

_state = {}


def pipeline_module():
    if "mod" not in _state:
        from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as mod

        _state["mod"] = mod
    return _state["mod"]


def stub():
    if "stub" not in _state:
        from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor

        s = types.SimpleNamespace()
        s.tokenizer = AutoTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
        s.image_processor = AutoImageProcessor.from_pretrained(MODEL, subfolder="text_encoder")
        s.video_processor = AutoVideoProcessor.from_pretrained(MODEL, subfolder="text_encoder")
        _state["stub"] = s
    return _state["stub"]


def video_ref(frames, sound=True, size=(768, 1344), samples=None):
    """A video reference of `frames` 24 fps frames, already at the encode size, with `samples` of 32 kHz sound
    (default: exactly frames / 24 s)."""
    video = np.zeros((frames, size[0], size[1], 3), np.uint8)
    if not sound:
        return pr.MiniMaxH3Reference(video=video, fps=24.0)
    if samples is None:
        samples = frames * RATE // 24
    return pr.MiniMaxH3Reference(video=video, fps=24.0, audio=torch.zeros(2, samples), sample_rate=RATE)


def audio_ref(samples):
    return pr.MiniMaxH3Reference(audio=torch.zeros(2, samples), sample_rate=RATE)


def image_ref(size=(768, 1344)):
    from PIL import Image

    return pr.MiniMaxH3Reference(image=Image.new("RGB", (size[1], size[0])))


def _fake_video(pixels):
    t = pixels.shape[2]
    return torch.zeros(1, 2, video_latent_num_frames(t), pixels.shape[3] // RATIO, pixels.shape[4] // RATIO)


def _fake_clip(pixels):
    return torch.zeros(1, 2, 1, pixels.shape[3] // RATIO, pixels.shape[4] // RATIO)


def _fake_audio(waveform):
    assert waveform.shape[-1] % 800 == 0
    return torch.zeros(2, 32, waveform.shape[-1] // 800)


def packed(prompt, references, num_frames, height=768, width=1344, verbose=True):
    mod = pipeline_module()
    prepared, num_frames = prepare_references(
        references, num_frames, RATE, reference_resize_mode="match", target_height=height, target_width=width
    )
    input_ids, tags, type_ids, pixel_values, grid_thw, kinds = mod.MiniMaxH3Pipeline._build_ref2va_presentation(
        stub(), prompt, prepared
    )
    encode_references(
        prepared,
        encode_clip=_fake_clip,
        encode_video=_fake_video,
        encode_audio=_fake_audio,
        latents_mean=[0.0],
        latents_std=[1.0],
        audio_latents_mean=[0.0] * 32,
        audio_latents_std=[1.0] * 32,
        patch_size=PATCH,
        raw_pixels=True,
    )
    nl, na = video_latent_num_frames(num_frames), audio_latent_num_frames(num_frames)
    layout = pr.build_ref2va_packed_sequence(tags, prepared, nl, height // RATIO, width // RATIO, na, PATCH)
    caps = mod.MiniMaxH3ArenaCaps.for_task("ref2va")
    prompt_ids = stub().tokenizer(prompt, add_special_tokens=False)["input_ids"]
    parts = dict(
        prompt=int(layout.text_indices.shape[0]),
        target_video=nl * (height // 32) * (width // 32),
        target_audio=2 * na,
        cond_video=layout.num_condition_video_rows,
        cond_audio=layout.num_condition_audio_rows,
    )
    assert sum(parts.values()) == layout.sequence_length
    capv = dict(
        prompt=caps.prompt,
        target_video=caps.video_rows,
        target_audio=caps.audio_rows,
        cond_video=caps.condition_video_rows,
        cond_audio=caps.condition_audio_rows,
    )
    over = [f"{k} {v} > {capv[k]}" for k, v in parts.items() if v > capv[k]]
    try:
        rung = mod.select_bucket(layout.sequence_length, mod.MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8)
    except ValueError as error:
        rung = f"none: {error}"
    info = dict(
        packed=layout.sequence_length,
        rung=rung,
        parts=parts,
        over=over,
        prompt_text_tokens=len(prompt_ids),
        vision_tokens=int((type_ids > 0).sum()),
        vision_patches=0 if pixel_values is None else int(pixel_values.shape[0]),
        grids=None if grid_thw is None else grid_thw.tolist(),
        refs=[
            dict(
                kind=r.kind,
                audio=r.has_audio,
                prepared_frames=None if r.frames is None else int(r.frames.shape[0]),
                latent=(r.num_latent_frames, r.latent_height, r.latent_width) if r.kind != "audio" else None,
                video_rows=r.num_video_rows if r.kind != "audio" else 0,
                audio_rows=r.num_audio_rows,
                blocks=len(r.block_timestamps),
            )
            for r in prepared
        ],
    )
    if verbose:
        print(info, flush=True)
    return info

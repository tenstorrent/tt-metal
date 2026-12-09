"""Packed rows of a ref2va request with one full-length video + audio reference, from the packing code.

Run: python_env/bin/python tt-project/t1667/rows.py   (arithmetic and one tokenizer load; no device, no model)
"""
import math
import re

import numpy as np
from transformers import AutoTokenizer
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames, video_latent_num_frames
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import (
    resolve_reference_image_size,
    sample_reference_video_frames,
    trim_reference_num_frames,
)
from models.tt_dit.pipelines.minimax_h3.policy import MINIMAX_H3_MAX_TEXT_TOKENS
from models.tt_dit.pipelines.minimax_h3.references import MINIMAX_H3_AUDIO_HOP

# The pipeline module needs a built ttnn to import: read the ladder from its source instead.
_SRC = open("models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py").read()
MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 = tuple(
    int(n) for n in re.findall(r"\d+", re.search(r"MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 = \(([^)]*)\)", _SRC).group(1))
)


def select_bucket(seq_len, ladder):
    for rung in ladder:
        if rung >= seq_len:
            return rung
    raise ValueError(f"{seq_len} is over the top rung {ladder[-1]}")


TOK = AutoTokenizer.from_pretrained("/home/smarton/models/minimax-h3/tokenizer")
VIDEO_MAX_PIXELS = 25165824  # text_encoder/video_preprocessor_config.json size.longest_edge


def ntok(text):
    return len(TOK(text, add_special_tokens=False)["input_ids"])


def rows(num_frames, tw, th, rw, rh, prompt_tokens, image=None, audio_rate=32000):
    """(total, parts) for a clip of num_frames at tw x th with a video + audio reference of rw x rh, >= clip length."""
    target_video = video_latent_num_frames(num_frames) * (th // 32) * (tw // 32)
    target_audio = 2 * audio_latent_num_frames(num_frames)
    h, w = resolve_reference_image_size(rw, rh, mode="match", target_width=tw, target_height=th)
    ref_frames = trim_reference_num_frames(num_frames)
    ref_video = video_latent_num_frames(ref_frames) * (h // 32) * (w // 32)
    samples = int(num_frames / 24 * audio_rate)
    ref_audio = 2 * math.ceil(samples / MINIMAX_H3_AUDIO_HOP)
    sampled, stamps = sample_reference_video_frames(np.zeros((num_frames, 1, 1, 3), np.uint8))
    vh, vw = smart_resize(len(sampled), h, w, temporal_factor=2, factor=32, min_pixels=4096, max_pixels=VIDEO_MAX_PIXELS)
    block = (vh // 32) * (vw // 32)
    text = ntok("<Audio 1>: ") + ntok("<Video 1>: ")
    text += sum(ntok(f"<{stamp:.1f} seconds>") + block + 2 for stamp in stamps)
    image_rows = 0
    if image is not None:
        ih, iw = resolve_reference_image_size(*image, mode="match", target_width=tw, target_height=th)
        image_rows = (ih // 32) * (iw // 32)
        text += ntok("<Picture 1>: ") + image_rows + 2
    text += prompt_tokens
    total = text + ref_video + image_rows + ref_audio + target_audio + target_video
    return total, dict(
        text=text, ref_video=ref_video, image=image_rows, ref_audio=ref_audio, target_audio=target_audio,
        target_video=target_video, ref_hw=(h, w), vision_hw=(vh, vw), blocks=len(stamps), block_tokens=block,
    )


if __name__ == "__main__":
    print("label tokens:", ntok("<Audio 1>: "), ntok("<Video 1>: "), ntok("<Picture 1>: "), ntok("<0.2 seconds>"), ntok("<12.8 seconds>"))
    print("prompt cap:", MINIMAX_H3_MAX_TEXT_TOKENS, "ladder:", MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8[-5:])
    sources = [(1920, 1080), (1344, 768), (1280, 720), (640, 480), (1440, 1080), (1080, 1920), (720, 1280),
               (1024, 1024), (854, 480), (2560, 1080), (1000, 1000), (960, 540), (3840, 2160), (1280, 960)]
    for frames, label in ((328, "13 s"), (345, "14 s"), (362, "15 s")):
        worst, seen = None, set()
        for rw in range(256, 4097, 16):
            for rh in range(256, 4097, 16):
                try:
                    hw = resolve_reference_image_size(rw, rh, mode="match", target_width=1344, target_height=768)
                except ValueError:
                    continue
                if hw in seen:
                    continue
                seen.add(hw)
                total, parts = rows(frames, 1344, 768, rw, rh, 0)
                if worst is None or total > worst[0]:
                    worst = (total, (rw, rh), parts)
        print(f"{label}: {len(seen)} resolved reference sizes")
        total, size, parts = worst
        print(f"{label} {frames} frames: worst reference {size}: {total} + prompt; parts {parts}")
        for prompt in (162, 512, 1016, MINIMAX_H3_MAX_TEXT_TOKENS):
            try:
                rung = select_bucket(total + prompt, MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8)
            except ValueError as error:
                rung = f"none ({error})"
            print(f"   prompt {prompt}: {total + prompt} rows -> rung {rung}; x2048: {math.ceil((total + prompt) / 2048) * 2048}")
        if frames == 328:
            for src in sources:
                total, parts = rows(frames, 1344, 768, *src, 0)
                print(f"   source {src}: {total} + prompt, ref {parts['ref_hw']} vision {parts['vision_hw']} x{parts['blocks']} text {parts['text']}")
            with_image = rows(frames, 1344, 768, 1920, 1080, 0, image=(1920, 1080))
            print("   16:9 video + 16:9 image:", with_image[0], "+ prompt")

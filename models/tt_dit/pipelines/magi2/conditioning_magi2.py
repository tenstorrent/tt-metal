# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 reference-image conditioning on the host (SandAI-org/MAGI-2-preview @ f68a0f9):

- the images argument and the prompt hint (`inference_engine.Magi2InferenceEngine._parse_image_paths`,
  `_parse_figure_id`, `_ensure_figure_tokens`);
- each image resized and encoded to a Wan2.2 latent (`resizepad`, `_encode_image`): the long edge scaled to the
  generation's long side ("original") or 320 x 320 ("square"), letterboxed on white, floored to a multiple of 32 by
  diffusers' VideoProcessor, rounded to bf16, then the Wan2.2 VAE encoder in fp32 (`vae2_2.Wan2_2_VAE.encode`);
- each image's special token: the text encoder output pooled over its "<Figure N>" tokens
  (`qwen35.Qwen35TextEncoder.get_special_token`);
- the text encoder's prompt normalisation (`qwen35.json_to_compact_markdown`): structured JSON prompts become compact
  markdown before tokenisation.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from typing import Any

import torch

FIGURE_HINT = "The first frame refers to <Figure 1>"
SQUARE_SIZE = 320  # ref_image_type "square"
VAE_SCALE_FACTOR = 32  # inference_engine: VideoProcessor(vae_scale_factor=2 * vae_stride[1])


def parse_images(images) -> dict[str, Any]:
    """`_parse_image_paths`: None / "" -> {}; a path or an image -> {"<Figure 1>": it}; a JSON object string (or a
    dict) -> {"<Figure N>": path, ...}."""
    if images is None:
        return {}
    if isinstance(images, dict):
        return {str(k): v for k, v in images.items()}
    if not isinstance(images, str):
        return {"<Figure 1>": images}
    value = images.strip()
    if not value:
        return {}
    if value.startswith("{"):
        return {str(k): str(v) for k, v in json.loads(value).items()}
    return {"<Figure 1>": value}


def figure_id(key: str) -> int:
    """`_parse_figure_id`: the first number in the key, else 1."""
    match = re.search(r"\d+", key)
    return int(match.group()) if match else 1


def ensure_figure_tokens(prompt: str) -> str:
    """`_ensure_figure_tokens`: a JSON object prompt gets `reference_layer` = [FIGURE_HINT]; any other prompt gets
    "reference_layer:" + FIGURE_HINT appended (no separator, as the reference). The hint names <Figure 1> whatever
    figures are given."""
    try:
        obj = json.loads(prompt)
        if not isinstance(obj, dict):
            raise ValueError("prompt JSON is not an object")
        obj["reference_layer"] = [FIGURE_HINT]
        return json.dumps(obj, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError, ValueError):
        return prompt + "reference_layer:" + FIGURE_HINT


# ---- qwen35.py: structured prompt -> compact markdown -------------------------------------------------------------


def _strip_empty(obj):
    if isinstance(obj, dict):
        return {
            key: value
            for key, value in ((key, _strip_empty(value)) for key, value in obj.items())
            if value is not None and value != [] and value != {}
        }
    if isinstance(obj, list):
        return [_strip_empty(value) for value in obj if value is not None]
    return obj


def _one_line(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(value.split())


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _pick(values: dict, keys: Iterable[str]) -> list[tuple[str, Any]]:
    return [(key, values[key]) for key in keys if key in values and values[key] not in (None, [], {})]


def json_to_compact_markdown(raw_json: str | dict[str, Any]) -> str:
    """`qwen35.json_to_compact_markdown`: a structured prompt (an object with "global_layer") as compact markdown;
    anything else unchanged."""
    obj = json.loads(raw_json.strip()) if isinstance(raw_json, str) else raw_json
    obj = _strip_empty(obj)
    if not isinstance(obj, dict) or "global_layer" not in obj:
        return raw_json if isinstance(raw_json, str) else json.dumps(raw_json, ensure_ascii=False)

    global_layer = _as_dict(obj.get("global_layer"))
    dynamic_layer = _as_dict(obj.get("dynamic_layer"))
    reference_layer = obj.get("reference_layer", [])

    lines: list[str] = []
    context = _one_line(global_layer.get("context"))
    description = _one_line(global_layer.get("description"))
    if context or description:
        lines.append(f"context: {context}" if context else "context")
        if description:
            lines.append(description)

    aesthetics = _as_dict(global_layer.get("aesthetics"))
    aesthetic_parts = []
    for label, key in (("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")):
        value = _one_line(aesthetics.get(key))
        if value:
            aesthetic_parts.append(f"{label}={value}")
    if aesthetic_parts:
        lines.append("aesthetics: " + "; ".join(aesthetic_parts))

    audio = _as_dict(global_layer.get("audio_baseline"))
    dialogue = _as_dict(audio.get("dialogue"))
    audio_parts = []
    language = _one_line(dialogue.get("language"))
    speakers = _as_list(dialogue.get("speaker_tags"))
    ambience = _one_line(audio.get("ambience"))
    if language:
        audio_parts.append(f"language={language}")
    if speakers:
        audio_parts.append("speakers=" + ",".join(map(_one_line, speakers)))
    if ambience:
        audio_parts.append(f"ambience={ambience}")
    if audio_parts:
        lines.append("audio: " + "; ".join(audio_parts))

    subjects = global_layer.get("alive_subjects_static")
    if isinstance(subjects, list) and subjects:
        lines.append("subjects:")
        for subject in subjects:
            if not isinstance(subject, dict):
                continue
            sid = _one_line(subject.get("subject_id"))
            desc = _one_line(subject.get("description"))
            position = _one_line(subject.get("position"))
            orientation = _one_line(subject.get("orientation"))
            attrs = []
            for key, value in _pick(
                _as_dict(subject.get("visual_attributes")),
                ["gender", "age_group", "ethnicity", "clothing", "appearance_details"],
            ):
                value = _one_line(value)
                if value:
                    attrs.append(f"{key}={value}")
            row = " - " + " | ".join([part for part in [sid, desc] if part])
            extra = "; ".join([part for part in [position, orientation] if part])
            if extra:
                row += f" ({extra})"
            if attrs:
                row += " :: " + "; ".join(attrs)
            lines.append(row)

    objects = global_layer.get("objects_static")
    if isinstance(objects, list) and objects:
        lines.append("objects:")
        for obj_item in objects:
            if not isinstance(obj_item, dict):
                continue
            oid = _one_line(obj_item.get("object_id"))
            desc = _one_line(obj_item.get("description"))
            shape = _one_line(obj_item.get("shape_and_color"))
            position = _one_line(obj_item.get("position"))
            row = " - " + " | ".join([part for part in [oid, desc] if part])
            details = "; ".join([part for part in [shape, position] if part])
            if details:
                row += " :: " + details
            lines.append(row)

    segments = dynamic_layer.get("timeline_segments")
    if isinstance(segments, list) and segments:
        lines.append("timeline:")
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            basic = _as_dict(segment.get("segment_basic_info"))
            timestamp = _one_line(basic.get("timestamp_range"))
            desc = _one_line(basic.get("segment_description"))
            head = f" - {timestamp}" if timestamp else " -"
            if desc:
                head += f" {desc}"
            lines.append(head.rstrip())

            segment_audio = _as_dict(segment.get("audio"))
            for dialogue_line in segment_audio.get("dialogue_lines", []) or []:
                if not isinstance(dialogue_line, dict):
                    continue
                speaker = _one_line(dialogue_line.get("speaker"))
                text = _one_line(dialogue_line.get("text"))
                timestamp = _one_line(dialogue_line.get("timestamp"))
                if text:
                    prefix = f"   - dialogue {speaker}: " if speaker else "   - dialogue: "
                    line = prefix + text
                    if timestamp:
                        line += f" ({timestamp})"
                    lines.append(line)

            for alive in segment.get("alive_subjects", []) or []:
                if not isinstance(alive, dict):
                    continue
                sid = _one_line(alive.get("subject_id"))
                action = _as_dict(alive.get("action"))
                parts = [
                    _one_line(action.get("primary_action")),
                    _one_line(action.get("interaction")),
                    _one_line(action.get("facial_expression")),
                ]
                parts = [part for part in parts if part]
                if parts:
                    lines.append(f"   - action {sid}: " + "; ".join(parts))

            for obj_item in segment.get("objects", []) or []:
                if not isinstance(obj_item, dict):
                    continue
                oid = _one_line(obj_item.get("object_id"))
                state = _as_dict(obj_item.get("dynamic_state"))
                parts = [_one_line(state.get("state_change")), _one_line(state.get("motion_detail"))]
                parts = [part for part in parts if part]
                if parts:
                    lines.append(f"   - objects {oid}: " + "; ".join(parts))

    if isinstance(reference_layer, list):
        lines.extend(str(line) for line in reference_layer if str(line).strip())

    return "\n".join(line for line in lines if line.strip())


def normalize_prompt(prompt: str) -> str:
    """`Qwen35TextEncoder._normalize_prompt`: the text the encoder tokenizes."""
    try:
        if isinstance(json.loads(prompt), (dict, list)):
            return json_to_compact_markdown(prompt)
    except (json.JSONDecodeError, TypeError):
        pass
    return prompt


# ---- special tokens -------------------------------------------------------------------------------------------------


def figure_token_indices(tokenizer, prompt: str, target: str, max_length: int) -> list[int] | None:
    """`Qwen35TextEncoder.get_target_token_indices`: the token indices overlapping the first `target` in the
    normalised prompt (None if it is not there)."""
    prompt = normalize_prompt(prompt)
    enc = tokenizer([prompt], return_tensors="pt", padding="longest", return_offsets_mapping=True,
                    max_length=max_length, truncation=True)  # fmt: skip
    start = prompt.find(target)
    if start == -1:
        return None
    end = start + len(target)
    return [
        i
        for i, (a, b) in enumerate(enc["offset_mapping"][0].tolist())
        if not (a == 0 and b == 0 and i != 0) and max(a, start) < min(b, end)
    ]


def special_tokens(tokenizer, prompt: str, figure_ids: list[int], text: torch.Tensor, max_length: int) -> torch.Tensor:
    """`Qwen35TextEncoder.get_special_token`: per figure, the mean of the prompt's encoder output `text` [T, D] (bf16)
    over its "<Figure N>" tokens, zero if the prompt does not name it -> [figures, D] in text's dtype."""
    out = []
    for i in figure_ids:
        idx = figure_token_indices(tokenizer, prompt, f"<Figure {int(i)}>", max_length)
        out.append(text[idx].mean(dim=0).clone() if idx else torch.zeros(text.shape[-1], dtype=text.dtype))
    return torch.stack(out, dim=0)


# ---- images ---------------------------------------------------------------------------------------------------------


def resizepad(image, th: int, tw: int):
    """`inference_engine.resizepad`: fit inside th x tw (Lanczos), centred on white."""
    from PIL import Image

    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size, width: {w}, height: {h}")
    scale = min(tw / w, th / h)
    target_w, target_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.convert("RGB").resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(resized, ((tw - target_w) // 2, (th - target_h) // 2))
    return canvas


def ref_image_target(size: tuple[int, int], ref_image_type: str, height: int, width: int) -> tuple[int, int]:
    """`_encode_image`'s (target_h, target_w) for an image of `size` (w, h) at generation size height x width."""
    if ref_image_type == "square":
        return SQUARE_SIZE, SQUARE_SIZE
    if ref_image_type == "original":
        max_length = max(height, width)
        w, h = size
        if w > h:
            return int(h * max_length / w), max_length
        return max_length, int(w * max_length / h)
    raise ValueError(f"Invalid ref_image_type: {ref_image_type}")


def preprocess_image(image, ref_image_type: str, height: int, width: int) -> torch.Tensor:
    """`_encode_image` up to the VAE: the image (path or PIL) -> fp32 (1, 3, 1, H, W) in [-1, 1], rounded to bf16 as
    the reference (it moves the pixels to its bf16 weight dtype before the encoder's fp32 cast)."""
    from diffusers.utils import load_image
    from diffusers.video_processor import VideoProcessor

    pil = load_image(image)
    th, tw = ref_image_target(pil.size, ref_image_type, height, width)
    img = VideoProcessor(vae_scale_factor=VAE_SCALE_FACTOR).preprocess(resizepad(pil, th, tw), height=th, width=tw)
    return img.to(torch.bfloat16).unsqueeze(2)[:, :3].float()


class Wan22ImageEncoder:
    """The Wan2.2 VAE encoder (MAGI-2 checkpoint `vae/Wan2.2_VAE.pth`) on the host in fp32, for single images:
    (1, 3, 1, H, W) in [-1, 1] -> normalised latent mean (48, H / 16, W / 16), `vae2_2.Wan2_2_VAE.encode` of a
    one-frame clip ((mu - mean) / std; one frame takes no temporal cache)."""

    DIM, Z_DIM, DIM_MULT, NUM_RES_BLOCKS, TEMPORAL_DOWNSAMPLE = 160, 48, [1, 2, 4, 4], 2, [False, True, True]

    def __init__(self, checkpoint: str, mean: list[float], std: list[float]):
        from ...models.vae.vae_wan2_1_encoder_host import WanEncoder, wan22_state_to_diffusers

        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        state = {k: v.float() for k, v in state.items() if k.startswith(("encoder.", "conv1."))}
        self.encoder = WanEncoder(base_dim=self.DIM, z_dim=self.Z_DIM, dim_mult=self.DIM_MULT,
                                  num_res_blocks=self.NUM_RES_BLOCKS, temperal_downsample=self.TEMPORAL_DOWNSAMPLE,
                                  is_residual=True, in_channels=12)  # fmt: skip
        self.encoder.load_state_dict(wan22_state_to_diffusers(state, num_res_blocks=self.NUM_RES_BLOCKS))
        for m in (self.encoder.encoder, self.encoder.quant_conv):
            m.eval().requires_grad_(False)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
        self.inv_std = (1.0 / torch.tensor(std, dtype=torch.float32)).view(1, -1, 1, 1, 1)

    @classmethod
    def from_checkpoint_dir(cls, checkpoint_dir: str, mean: list[float], std: list[float]) -> "Wan22ImageEncoder":
        return cls(os.path.join(checkpoint_dir, "vae", "Wan2.2_VAE.pth"), mean, std)

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        from ...models.vae.vae_wan2_1_encoder_host import patchify

        assert image.shape[:3] == (1, 3, 1), image.shape
        mu = self.encoder.encode(patchify(image.float(), 2))[:, : self.Z_DIM]
        return ((mu - self.mean) * self.inv_std)[0, :, 0]

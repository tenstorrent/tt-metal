# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 serving policy: the envelope of requests a deployment commits to serving.

Enforced at two points: `admit_request` checks a request from metadata before it is queued, and
`references.check_references` checks the decoded references when the pipeline prepares them.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

# MINIMAX_H3_SHORT_EDGE, MINIMAX_H3_MAX_REFERENCE_AUDIOS, MINIMAX_H3_MAX_REFERENCES and the
# MINIMAX_H3_REFERENCE_CLIP* limits are unused here: they are re-exported for the server, which imports
# every H3 value from this module.
from .packing import MINIMAX_H3_SHORT_EDGE  # noqa: F401
from .packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_CANVAS_MULTIPLE,
    MINIMAX_H3_FPS,
    MINIMAX_H3_FRAMES_PER_CHUNK,
    MINIMAX_H3_LATENTS_PER_CHUNK,
    MINIMAX_H3_MAX_ASPECT_RATIO,
    MINIMAX_H3_MAX_PIXELS,
    MINIMAX_H3_MIN_ASPECT_RATIO,
    align_num_frames,
    resolve_canvas_size,
)
from .packing_ref2va import (  # noqa: F401
    MINIMAX_H3_MAX_REFERENCE_AUDIOS,
    MINIMAX_H3_MAX_REFERENCE_IMAGES,
    MINIMAX_H3_MAX_REFERENCE_VIDEOS,
    MINIMAX_H3_MAX_REFERENCES,
    MINIMAX_H3_REFERENCE_CLIP_MAX_S,
    MINIMAX_H3_REFERENCE_CLIP_MIN_S,
    MINIMAX_H3_REFERENCE_CLIPS_MAX_S,
    MiniMaxH3Reference,
    MiniMaxH3ReferenceClip,
    check_reference_aspect_ratio,
    check_reference_clip,
    check_reference_clips,
    check_reference_kinds,
    resolve_reference_image_size,
    sample_reference_video_frames,
)

MINIMAX_H3_ASPECT_RATIOS = ((21, 9), (16, 9), (4, 3), (1, 1), (3, 4), (9, 16))
MINIMAX_H3_DEFAULT_ASPECT_RATIO = (16, 9)


def get_num_frames(duration_s: float) -> int:
    """Frames generated for `duration_s` seconds: the 24 fps count, snapped up to the next `17n + 5`."""
    return align_num_frames(round(duration_s * MINIMAX_H3_FPS))


MINIMAX_H3_DURATIONS_S = tuple(range(4, 16))
MINIMAX_H3_DEFAULT_DURATION_S = 5
# Frame counts the shortest and longest served durations resolve to: 107 and 362.
MINIMAX_H3_MIN_NUM_FRAMES = get_num_frames(MINIMAX_H3_DURATIONS_S[0])
MINIMAX_H3_MAX_NUM_FRAMES = get_num_frames(MINIMAX_H3_DURATIONS_S[-1])

# Served denoising step count.
MINIMAX_H3_NUM_INFERENCE_STEPS = 50

# fl2va keyframe rows in the prompt arena, fixed by the checkpoint. Per keyframe: "<Picture i>: "
# label (6 tokens), <|vision_start|>, one <|image_pad|> per merged 32x32 patch, <|vision_end|>.
# The largest canvas resolve_canvas_size can produce is 576x1856 (a 1:4 keyframe snaps above the
# area cap) = 18*58 = 1044 patches -> 1052 rows/keyframe; two keyframes = 2104 -> 2112 tile-aligned.
MINIMAX_H3_MAX_KEYFRAME_TOKENS = 2112

# Longest prompt a t2va/fl2va deployment accepts; the prompt arena cap is derived from it. The
# default 3008 fills a 5120-row prompt arena (5120 - 2112), the arena the shipped bucket ladder was
# sized around; the model itself imposes no prompt limit. Must be a multiple of TILE_SIZE so the
# derived cap stays tile-aligned, and the caps sum must still fit the top rung (3680 with the
# default ladder).
MINIMAX_H3_MAX_TEXT_TOKENS = int(os.environ.get("MINIMAX_H3_MAX_TEXT_TOKENS", 3008))

# Served ref2va image resize mode; other modes are rejected on the request path.
MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE = "match"

# MiniMax API limits on an fl2va keyframe, enforced by `admit_request` and `validate_fl2va`.
MINIMAX_H3_KEYFRAME_MIN_SIDE = 256
MINIMAX_H3_KEYFRAME_MAX_SIDE = 5760

# MiniMax API limits on a ref2va reference image or video, enforced by `admit_request` and
# `references.check_references`. They also keep every reference at or above the VAE encoder's 256 px tile.
MINIMAX_H3_REFERENCE_MIN_SIDE = 256
MINIMAX_H3_REFERENCE_MAX_SIDE = 5760


def minimax_h3_parse_aspect_ratio(value: str) -> tuple[int, int]:
    """`"16:9"` -> `(16, 9)`, restricted to the published set (rejects rather than rounds)."""
    text = str(value).strip().replace("x", ":").replace("/", ":")
    parts = text.split(":")
    if len(parts) != 2 or not all(part.strip().isdigit() for part in parts):
        raise ValueError(
            f"aspect_ratio must look like 'W:H' (got {value!r}); supported: "
            + ", ".join(f"{w}:{h}" for w, h in MINIMAX_H3_ASPECT_RATIOS)
        )
    pair = (int(parts[0]), int(parts[1]))
    if pair not in MINIMAX_H3_ASPECT_RATIOS:
        raise ValueError(
            f"aspect_ratio {pair[0]}:{pair[1]} is not served; supported: "
            + ", ".join(f"{w}:{h}" for w, h in MINIMAX_H3_ASPECT_RATIOS)
        )
    return pair


def check_keyframe_aspect_ratio(aspect_ratio: tuple[int, int] | None, has_keyframe: bool) -> None:
    """A keyframe decides the output's shape, so an explicit `aspect_ratio` next to one is refused, not ignored."""
    if has_keyframe and aspect_ratio is not None:
        raise ValueError("aspect_ratio must not be set with a keyframe; the output follows the keyframe's shape")


def minimax_h3_frames_are_aligned(num_frames: int) -> bool:
    """`num_frames` must be `17n + 5`: 124, 243, 362, ..."""
    return (
        num_frames >= MINIMAX_H3_LATENTS_PER_CHUNK
        and num_frames % MINIMAX_H3_FRAMES_PER_CHUNK == MINIMAX_H3_LATENTS_PER_CHUNK
    )


def validate_duration(duration_s: float) -> None:
    """`duration_s` must be one of the served whole-second durations."""
    if duration_s != int(duration_s) or int(duration_s) not in MINIMAX_H3_DURATIONS_S:
        raise ValueError(
            f"duration must be a whole number of seconds from {MINIMAX_H3_DURATIONS_S[0]} "
            f"to {MINIMAX_H3_DURATIONS_S[-1]}; got {duration_s:g}"
        )


def validate_num_frames(num_frames: int) -> None:
    """`num_frames` must align into the frame counts the served durations produce, 4 s (107) to 15 s (362).

    Bounds are on the aligned count so a request of exactly 15 s, which aligns up to 15.083 s, is served.
    """
    aligned = align_num_frames(num_frames)
    if not MINIMAX_H3_MIN_NUM_FRAMES <= aligned <= MINIMAX_H3_MAX_NUM_FRAMES:
        raise ValueError(
            f"num_frames {num_frames} aligns to {aligned} ({aligned / MINIMAX_H3_FPS:.2f} s); served lengths are "
            f"{MINIMAX_H3_MIN_NUM_FRAMES} to {MINIMAX_H3_MAX_NUM_FRAMES} frames "
            f"({MINIMAX_H3_DURATIONS_S[0]} to {MINIMAX_H3_DURATIONS_S[-1]} s)"
        )


def validate_request(
    *,
    image: Image.Image | None,
    last_image: Image.Image | None,
    references: Sequence[MiniMaxH3Reference] | None,
    aspect_ratio: tuple[int, int] | None,
    height: int | None,
    width: int | None,
    num_frames: int | None,
) -> None:
    """Reject a request outside the served envelope. A `num_frames` of None is left to the references."""
    validate_input(
        image=image,
        last_image=last_image,
        references=references,
        aspect_ratio=aspect_ratio,
        height=height,
        width=width,
    )
    if num_frames is not None:
        validate_num_frames(num_frames)


def validate_input(
    *,
    image: Image.Image | None,
    last_image: Image.Image | None,
    aspect_ratio: tuple[int, int] | None,
    height: int | None,
    width: int | None,
    references: Sequence[MiniMaxH3Reference] | None = None,
) -> None:
    """Reject inputs outside the served envelope; references make it ref2va, any keyframe fl2va.

    A None `aspect_ratio` is `MINIMAX_H3_DEFAULT_ASPECT_RATIO` for t2va and ref2va.
    """
    if (height is None) != (width is None):
        raise ValueError("pass both height and width, or neither")
    check_keyframe_aspect_ratio(aspect_ratio, image is not None or last_image is not None)
    aspect_ratio = aspect_ratio or MINIMAX_H3_DEFAULT_ASPECT_RATIO
    if references is not None:
        if image is not None or last_image is not None:
            raise ValueError("references (ref2va) and image/last_image (fl2va) are different tasks")
        validate_ref2va(aspect_ratio=aspect_ratio, height=height, width=width)
    elif image is None and last_image is None:
        validate_t2va(aspect_ratio=aspect_ratio, height=height, width=width)
    else:
        validate_fl2va(image=image, last_image=last_image, height=height, width=width)


def validate_t2va(*, aspect_ratio: tuple[int, int], height: int | None, width: int | None) -> None:
    """`aspect_ratio` must be a published ratio unless an explicit canvas replaces it."""
    _validate_canvas("T2VA", aspect_ratio, height, width)


def validate_fl2va(
    *,
    image: Image.Image | None,
    last_image: Image.Image | None,
    height: int | None,
    width: int | None,
) -> None:
    """Every keyframe must be within the side and aspect ratio limits, and an explicit canvas must be servable."""
    for name, keyframe in (("image", image), ("last_image", last_image)):
        if keyframe is not None:
            _validate_keyframe_size(name, *keyframe.size)
    if height is not None:
        _validate_explicit_canvas(height, width)


def _validate_keyframe_aspect_ratio(name: str, width: int, height: int) -> None:
    if not MINIMAX_H3_MIN_ASPECT_RATIO <= width / height <= MINIMAX_H3_MAX_ASPECT_RATIO:
        raise ValueError(f"{name} is {width}x{height}; its aspect ratio must be from 1:4 to 4:1")


def _validate_keyframe_size(name: str, width: int, height: int) -> None:
    _validate_keyframe_aspect_ratio(name, width, height)
    if not (MINIMAX_H3_KEYFRAME_MIN_SIDE <= min(width, height) and max(width, height) <= MINIMAX_H3_KEYFRAME_MAX_SIDE):
        raise ValueError(
            f"{name} is {width}×{height}; each side must be from {MINIMAX_H3_KEYFRAME_MIN_SIDE} to "
            f"{MINIMAX_H3_KEYFRAME_MAX_SIDE} px"
        )


def check_reference_size(name: str, width: int, height: int) -> None:
    """A reference image or video must be within 1:4 and 4:1, and each side within the MiniMax API limits."""
    check_reference_aspect_ratio(name, width, height)
    if not (
        MINIMAX_H3_REFERENCE_MIN_SIDE <= min(width, height) and max(width, height) <= MINIMAX_H3_REFERENCE_MAX_SIDE
    ):
        raise ValueError(
            f"{name} is {width}×{height}; each side must be from {MINIMAX_H3_REFERENCE_MIN_SIDE} to "
            f"{MINIMAX_H3_REFERENCE_MAX_SIDE} px"
        )


def validate_ref2va(*, aspect_ratio: tuple[int, int], height: int | None, width: int | None) -> None:
    """`aspect_ratio` must be a published ratio unless an explicit canvas replaces it."""
    _validate_canvas("Ref2VA", aspect_ratio, height, width)


def _validate_canvas(task: str, aspect_ratio: tuple[int, int], height: int | None, width: int | None) -> None:
    if height is not None:
        _validate_explicit_canvas(height, width)
    elif aspect_ratio not in MINIMAX_H3_ASPECT_RATIOS:
        raise ValueError(
            f"aspect_ratio {aspect_ratio} is not served for {task}; supported: "
            + ", ".join(f"{w}:{h}" for w, h in MINIMAX_H3_ASPECT_RATIOS)
        )


def _validate_explicit_canvas(height: int, width: int) -> None:
    # Derived canvases may round slightly above the area cap; an explicit one may not.
    if height % MINIMAX_H3_CANVAS_MULTIPLE or width % MINIMAX_H3_CANVAS_MULTIPLE:
        raise ValueError(f"canvas {height}x{width} must be a multiple of {MINIMAX_H3_CANVAS_MULTIPLE} on both axes")
    if height * width > MINIMAX_H3_MAX_PIXELS:
        raise ValueError(f"canvas {height}x{width} exceeds the {MINIMAX_H3_MAX_PIXELS}-pixel area cap")
    if not MINIMAX_H3_MIN_ASPECT_RATIO <= (width / height) <= MINIMAX_H3_MAX_ASPECT_RATIO:
        raise ValueError(f"canvas {height}x{width} is outside the 1:4 to 4:1 aspect ratio range")


@dataclass(frozen=True)
class MiniMaxH3ReferenceInfo:
    """Container metadata for one ref2va reference; `size` is `(width, height)`."""

    name: str
    kind: str
    size: tuple[int, int] | None = None
    fps: float | None = None
    audio_channels: int | None = None
    duration_s: float | None = None


class MiniMaxH3AdmissionError(ValueError):
    """Every reason `admit_request` rejected a request.

    `errors` holds `(name, message)` pairs: `name` is the keyframe key or `MiniMaxH3ReferenceInfo.name`
    the problem is about, or None when it is about the request as a whole.
    """

    def __init__(self, errors: list[tuple[str | None, str]]):
        super().__init__("; ".join(message for _, message in errors))
        self.errors = errors


def _collect(errors: list[tuple[str | None, str]], name: str | None, check, *args):
    """Run `check`, returning its result, or None after recording its error."""
    try:
        return check(*args)
    except ValueError as error:
        errors.append((name, str(error)))
        return None


def _check_reference_media(reference: MiniMaxH3ReferenceInfo) -> None:
    if reference.kind == "video" and not (reference.fps and reference.fps > 0):
        raise ValueError(f"{reference.name} reports no frame rate")
    if reference.kind == "audio" and reference.audio_channels is None:
        raise ValueError(f"{reference.name} has no audio stream")
    if reference.audio_channels is not None and reference.audio_channels not in (1, MINIMAX_H3_AUDIO_CHANNELS):
        raise ValueError(f"{reference.name} has {reference.audio_channels} audio channels; must be mono or stereo")
    if reference.kind == "video" and reference.size is None:
        raise ValueError(f"{reference.name} has no video stream")
    check_reference_clip(reference.name, reference.kind, reference.duration_s)


def admit_request(
    *,
    aspect_ratio: str | None,
    duration_s: float | None,
    height: int | None,
    width: int | None,
    keyframe_sizes: Mapping[str, tuple[int, int]] | None = None,
    references: Sequence[MiniMaxH3ReferenceInfo] | None = None,
) -> None:
    """Reject an unserved request from metadata alone, before queueing; `validate_request` checks decoded inputs.

    Covers the canvas, the duration, keyframe sizes and no `aspect_ratio` beside a keyframe, and per reference
    its shape, streams and clip length; across references, the per-kind counts and the combined video and audio
    durations, a video's soundtrack counting as an audio reference. Raises `MiniMaxH3AdmissionError` listing
    every problem found, not only the first.
    """
    errors: list[tuple[str | None, str]] = []
    parsed_aspect_ratio = None
    if aspect_ratio is not None:
        parsed_aspect_ratio = _collect(errors, None, minimax_h3_parse_aspect_ratio, aspect_ratio)
    if duration_s is not None:
        _collect(errors, None, validate_duration, duration_s)
    if (height is None) != (width is None):
        errors.append((None, "pass both height and width, or neither"))
    elif height is not None:
        _collect(errors, None, _validate_explicit_canvas, height, width)
    if keyframe_sizes:
        _collect(errors, None, check_keyframe_aspect_ratio, parsed_aspect_ratio, True)
    for name, size in (keyframe_sizes or {}).items():
        _collect(errors, name, _validate_keyframe_size, name, *size)
    if references is not None:
        if keyframe_sizes:
            errors.append((None, "references (ref2va) and keyframes (fl2va) are different tasks"))
        _collect(errors, None, check_reference_kinds, [reference.kind for reference in references])
        clips = [
            MiniMaxH3ReferenceClip(reference.kind, reference.duration_s, reference.audio_channels is not None)
            for reference in references
        ]
        _collect(errors, None, check_reference_clips, clips)
    for reference in references or ():
        if reference.size is not None:
            _collect(errors, reference.name, check_reference_size, reference.name, *reference.size)
        _collect(errors, reference.name, _check_reference_media, reference)
    if errors:
        raise MiniMaxH3AdmissionError(errors)


def served_canvases() -> tuple[tuple[int, int], ...]:
    """The unique `(height, width)` canvases the served aspect ratios resolve to, in ratio order."""
    seen: dict[tuple[int, int], None] = {}
    for aspect_width, aspect_height in MINIMAX_H3_ASPECT_RATIOS:
        seen.setdefault(resolve_canvas_size(aspect_width, aspect_height), None)
    return tuple(seen)


def served_reference_image_sizes(target_height: int, target_width: int) -> tuple[tuple[int, int], ...]:
    """One representative match-mode `(height, width)` per distinct vision-run token count."""
    by_tokens: dict[int, tuple[int, int]] = {}
    multiple = MINIMAX_H3_CANVAS_MULTIPLE
    large = 4096
    for height in range(MINIMAX_H3_REFERENCE_MIN_SIDE, large + 1, multiple):
        for width in range(MINIMAX_H3_REFERENCE_MIN_SIDE, large + 1, multiple):
            if width > 4 * height or height > 4 * width:
                continue
            size = resolve_reference_image_size(
                width,
                height,
                mode=MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE,
                target_width=target_width,
                target_height=target_height,
            )
            by_tokens.setdefault((size[0] // multiple) * (size[1] // multiple), size)
    return tuple(by_tokens[tokens] for tokens in sorted(by_tokens))


def served_reference_canvases() -> tuple[tuple[int, int], ...]:
    """One served canvas per distinct area (same-area canvases produce identical run shapes)."""
    by_area: dict[int, tuple[int, int]] = {}
    for canvas in served_canvases():
        by_area.setdefault(canvas[0] * canvas[1], canvas)
    return tuple(by_area[area] for area in sorted(by_area))


def decodable_canvases() -> tuple[tuple[int, int], ...]:
    """Every `(height, width)` canvas `resolve_canvas_size` produces over the 1:4 to 4:1 range, sorted.

    A keyframe's canvas depends only on its aspect ratio, so holding the long side at the maximum and
    sweeping the short side covers every canvas, including those of the published ratios.
    """
    long_side = MINIMAX_H3_KEYFRAME_MAX_SIDE
    short_min = max(MINIMAX_H3_KEYFRAME_MIN_SIDE, -(-long_side // 4))
    canvases = set()
    for short in range(short_min, long_side + 1):
        canvases.add(resolve_canvas_size(long_side, short))
        canvases.add(resolve_canvas_size(short, long_side))
    return tuple(sorted(canvases))


# Vision-tower patches of the largest keyframe (4 per merged 32x32 patch). The tower's ring SDPA runs
# only for a single unpadded keyframe, so this bounds its K/V gather on the non-ref2va tasks.
MINIMAX_H3_MAX_DECODABLE_KEYFRAME_PATCHES = max(
    4 * (height // MINIMAX_H3_CANVAS_MULTIPLE) * (width // MINIMAX_H3_CANVAS_MULTIPLE)
    for height, width in decodable_canvases()
)


# Vision-tower patches at the reference caps: every image and every video block at the largest canvas
# above (576x1856 = 1,044 merged 32x32 tokens, 4 patches each: 4,176 per block; a `match` image rounds up to
# it and a video's own-aspect canvas is one of them) and every video at the longest duration (16 blocks):
# 238,032.
MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES = MINIMAX_H3_MAX_DECODABLE_KEYFRAME_PATCHES
MINIMAX_H3_MAX_REFERENCE_PATCHES = MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES * (
    MINIMAX_H3_MAX_REFERENCE_IMAGES
    + MINIMAX_H3_MAX_REFERENCE_VIDEOS
    * len(sample_reference_video_frames(np.zeros((MINIMAX_H3_MAX_NUM_FRAMES, 1, 1, 3), np.uint8))[1])
)


def served_keyframe_layouts(patch_alignment: int) -> tuple[tuple[int, tuple[int, int]], ...]:
    """One `(n_keyframes, canvas)` per vision-tower program set an fl2va request can reach.

    The tower pads the patch count to `patch_alignment`. It runs ring attention only for one keyframe
    that needs no pad; everything else is windowed, and windowed programs depend only on the padded
    size (the window count is kept out of the key).
    """
    canvases = decodable_canvases()
    multiple = MINIMAX_H3_CANVAS_MULTIPLE

    def patches(canvas: tuple[int, int]) -> int:
        return 4 * (canvas[0] // multiple) * (canvas[1] // multiple)

    by_key: dict[tuple[int, bool], tuple[int, tuple[int, int]]] = {}
    for n_keyframes in (1, 2):
        for canvas in sorted(canvases, key=lambda canvas: (patches(canvas), canvas)):
            total = n_keyframes * patches(canvas)
            padded = -(-total // patch_alignment) * patch_alignment
            by_key.setdefault((padded, n_keyframes == 1 and padded == total), (n_keyframes, canvas))
    return tuple(by_key[key] for key in sorted(by_key))


def served_envelope(task: str, *, patch_alignment: int | None = None) -> Iterator:
    """The vision-layout warm units a deployment must compile.

    t2va yields `(n_keyframes, canvas)` and needs the vision tower's `patch_alignment`
    (`sp_factor * TILE_SIZE`); ref2va yields `(canvas, image_size)`.
    """
    if task == "t2va":
        if patch_alignment is None:
            raise ValueError("served_envelope('t2va') needs patch_alignment")
        yield 0, None
        yield from served_keyframe_layouts(patch_alignment)
        return
    if task != "ref2va":
        raise NotImplementedError(f"served_envelope is not defined for task {task!r}")
    for canvas in served_reference_canvases():
        for size in served_reference_image_sizes(*canvas):
            yield canvas, size

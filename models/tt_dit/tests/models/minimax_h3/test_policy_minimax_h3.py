# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for the MiniMax-H3 serving policy: the served envelope must resolve to geometry
the pipeline can pack, and the text budget must sit exactly inside the prompt arena cap."""

import itertools
import math
import re

import numpy as np
import pytest
import torch
from PIL import Image

from ....encoders.qwen3vl.model_qwen3vl import dynamic_length_warm_rows, prompt_warm_walk
from ....models.vae.minimax_h3.vae_minimax_h3 import DEFAULT_TILE_OVERLAP, DEFAULT_TILE_SIZE, split_tiles
from ....pipelines.minimax_h3 import packing as p
from ....pipelines.minimax_h3 import packing_ref2va as rp
from ....pipelines.minimax_h3 import policy
from ....pipelines.minimax_h3 import references as R
from ....pipelines.minimax_h3.pipeline_minimax_h3 import (
    MINIMAX_H3_BUCKET_LADDER,
    MINIMAX_H3_REF2VA_BUCKET_LADDER,
    MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8,
    MINIMAX_H3_REF2VA_PRESENTATION_RUNGS,
    MINIMAX_H3_VISION_PATCH_LADDER,
    MiniMaxH3ArenaCaps,
    select_bucket,
    validate_bucket_ladder,
)


@pytest.mark.parametrize("aspect", policy.MINIMAX_H3_ASPECT_RATIOS)
def test_served_ratio_resolves_to_aligned_canvas(aspect):
    height, width = p.resolve_canvas_size(*aspect)
    assert height > 0 and width > 0
    assert height % p.MINIMAX_H3_CANVAS_MULTIPLE == 0
    assert width % p.MINIMAX_H3_CANVAS_MULTIPLE == 0


def test_served_canvases_are_unique_and_ordered():
    canvases = policy.served_canvases()
    assert len(canvases) == len(set(canvases))
    assert canvases[0] == p.resolve_canvas_size(*policy.MINIMAX_H3_ASPECT_RATIOS[0])


def test_decodable_canvases_cover_every_resolvable_ratio():
    canvases = policy.decodable_canvases()
    assert len(canvases) == 95
    multiple = p.MINIMAX_H3_CANVAS_MULTIPLE
    swept = {
        p.resolve_canvas_size(width, height)
        for height in range(multiple, 4096 + 1, multiple)
        for width in range(multiple, 4096 + 1, multiple)
        if p.MINIMAX_H3_MIN_ASPECT_RATIO <= width / height <= p.MINIMAX_H3_MAX_ASPECT_RATIO
    }
    assert swept == set(canvases)
    assert set(policy.served_canvases()) <= swept


def _tower_program_key(n_keyframes: int, canvas: tuple[int, int], alignment: int) -> tuple[int, bool]:
    total = n_keyframes * 4 * (canvas[0] // p.MINIMAX_H3_CANVAS_MULTIPLE) * (canvas[1] // p.MINIMAX_H3_CANVAS_MULTIPLE)
    padded = -(-total // alignment) * alignment
    return padded, n_keyframes == 1 and padded == total


def test_served_envelope_covers_every_fl2va_tower_program():
    alignment = 32 * 32
    units = list(policy.served_envelope("t2va", patch_alignment=alignment))
    assert units[0] == (0, None)
    assert len(units) == len(set(units))

    step = 16
    sides = range(policy.MINIMAX_H3_KEYFRAME_MIN_SIDE, policy.MINIMAX_H3_KEYFRAME_MAX_SIDE + 1, step)
    reachable = {
        p.resolve_canvas_size(width, height)
        for width in sides
        for height in sides
        if max(width, height) <= 4 * min(width, height)
    }
    swept_keys = {_tower_program_key(n, canvas, alignment) for n in (1, 2) for canvas in reachable}
    unit_keys = [_tower_program_key(n, canvas, alignment) for n, canvas in units[1:]]
    assert len(unit_keys) == len(set(unit_keys))
    assert set(unit_keys) == swept_keys
    assert all(canvas in reachable for _n, canvas in units[1:])


def test_served_envelope_t2va_needs_patch_alignment(expect_error):
    with expect_error(ValueError, "patch_alignment"):
        list(policy.served_envelope("t2va"))


def test_served_envelope_covers_ref2va_image_sizes():
    units = list(policy.served_envelope("ref2va"))
    assert len(units) == len(set(units))
    for canvas in policy.served_reference_canvases():
        sizes = policy.served_reference_image_sizes(*canvas)
        assert sizes
        for size in sizes:
            assert (canvas, size) in units


def test_served_reference_canvases_are_one_per_area():
    canvases = policy.served_reference_canvases()
    areas = [height * width for height, width in canvases]
    assert len(areas) == len(set(areas))
    served_areas = {height * width for height, width in policy.served_canvases()}
    assert set(areas) == served_areas


def test_served_reference_image_sizes_are_one_per_token_count():
    for canvas in policy.served_reference_canvases():
        sizes = policy.served_reference_image_sizes(*canvas)
        tokens = [(h // p.MINIMAX_H3_CANVAS_MULTIPLE) * (w // p.MINIMAX_H3_CANVAS_MULTIPLE) for h, w in sizes]
        assert len(tokens) == len(set(tokens))


def test_swept_token_counts_close_over_continuous_aspects():
    """The sweeps sample the ratio space on a finite grid; this probe checks the grid is dense
    enough that no continuous input aspect reaches a token count the grid missed."""
    import random

    multiple = p.MINIMAX_H3_CANVAS_MULTIPLE
    image_tokens_by_canvas = {
        canvas: {(h // multiple) * (w // multiple) for h, w in policy.served_reference_image_sizes(*canvas)}
        for canvas in policy.served_reference_canvases()
    }

    rng = random.Random(0)
    for _ in range(50_000):
        ratio = rng.uniform(0.25, 4.0)
        for target, image_tokens in image_tokens_by_canvas.items():
            size = rp.resolve_reference_image_size(
                round(1000 * ratio), 1000, mode="match", target_width=target[1], target_height=target[0]
            )
            assert (size[0] // multiple) * (size[1] // multiple) in image_tokens


def test_served_envelope_rejects_unknown_task(expect_error):
    with expect_error(NotImplementedError, "is not defined for task"):
        list(policy.served_envelope("fl2va"))


def test_served_reference_image_sizes_deduped_and_stable():
    for canvas in policy.served_canvases():
        sizes = policy.served_reference_image_sizes(*canvas)
        assert sizes == policy.served_reference_image_sizes(*canvas)
        assert len(sizes) == len(set(sizes))
        for height, width in sizes:
            assert height % p.MINIMAX_H3_CANVAS_MULTIPLE == 0
            assert width % p.MINIMAX_H3_CANVAS_MULTIPLE == 0


def test_ref2va_presentation_ladder_pad_to_rung(expect_error):
    caps = MiniMaxH3ArenaCaps.for_task("ref2va")
    ladder = tuple(rung for rung in MINIMAX_H3_REF2VA_PRESENTATION_RUNGS if rung < caps.prompt) + (caps.prompt,)
    assert ladder[-1] == caps.prompt
    assert all(rung % 1024 == 0 for rung in ladder)
    assert list(ladder) == sorted(set(ladder))
    for seq_len in range(1, ladder[-1] + 1):
        assert select_bucket(seq_len, ladder) == min(rung for rung in ladder if rung >= seq_len)
    with expect_error(ValueError, "exceeds the top bucket"):
        select_bucket(ladder[-1] + 1, ladder)


@pytest.mark.parametrize("num_frames,expected", [(1, 5), (5, 5), (6, 22), (22, 22), (120, 124), (192, 192)])
def test_align_num_frames(num_frames, expected):
    assert policy.align_num_frames(num_frames) == expected


@pytest.mark.parametrize("duration_s,expected", [(4, 107), (4.5, 124), (5, 124), (10, 243), (15, 362)])
def test_get_num_frames(duration_s, expected):
    assert policy.get_num_frames(duration_s) == expected


@pytest.mark.parametrize("duration_s", policy.MINIMAX_H3_DURATIONS_S)
def test_served_duration_aligns_to_encodable_frame_count(duration_s):
    frames = policy.align_num_frames(duration_s * p.MINIMAX_H3_FPS)
    assert frames % p.MINIMAX_H3_FRAMES_PER_CHUNK == p.MINIMAX_H3_LATENTS_PER_CHUNK


def test_text_budget_fills_prompt_cap():
    caps = MiniMaxH3ArenaCaps()
    assert policy.MINIMAX_H3_MAX_TEXT_TOKENS + policy.MINIMAX_H3_MAX_KEYFRAME_TOKENS == caps.prompt
    caps.validate()


def test_prompt_pad_warm_lengths_are_every_padded_prompt_below_the_cap():
    caps = MiniMaxH3ArenaCaps()
    alignment = 1024
    padded = {-(-length // alignment) * alignment for length in range(1, caps.prompt + 1)}
    assert padded - {caps.prompt} == set(range(alignment, caps.prompt, alignment))


def _vision_rows(alignment: int) -> list[int]:
    # One row per merged 32x32 patch plus 8 template rows per keyframe: 6 label tokens, vision start, vision end.
    multiple = p.MINIMAX_H3_CANVAS_MULTIPLE
    return [n * ((h // multiple) * (w // multiple) + 8) for n, (h, w) in policy.served_keyframe_layouts(alignment)]


@pytest.mark.parametrize(("alignment", "passes", "dynamic_passes"), [(256, 32, 30), (1024, 9, 9)])
def test_prompt_warm_walk_covers_every_unit_and_every_length(alignment, passes, dynamic_passes):
    cap = MiniMaxH3ArenaCaps().prompt

    def span(vision_rows: int) -> tuple[int, int]:
        budget = min(policy.MINIMAX_H3_MAX_TEXT_TOKENS, cap - vision_rows)
        return -(-(vision_rows + 1) // alignment) * alignment, -(-(vision_rows + budget) // alignment) * alignment

    spans = [span(rows) for rows in (0, *_vision_rows(alignment))]
    walk = prompt_warm_walk(spans, alignment)
    reachable = {length for first, last in spans for length in range(first, last + 1, alignment)}
    assert {unit for unit, _ in walk} == set(range(len(spans)))
    assert {length for _, length in walk} == reachable == set(range(alignment, cap + 1, alignment))
    assert all(spans[unit][0] <= length <= spans[unit][1] for unit, length in walk)
    assert len(walk) == len(set(walk)) == passes
    assert sum(len(range(first, last + 1, alignment)) for first, last in spans) == {256: 355, 1024: 33}[alignment]
    # The `dynamic_length` decoder needs every length up to 128 rows per chip, and the cap.
    sp_factor = alignment // 32
    lengths = {rows * sp_factor for rows in dynamic_length_warm_rows(cap // sp_factor)}
    short = prompt_warm_walk(spans, alignment, lengths=lengths)
    assert lengths <= {length for _, length in short} and {unit for unit, _ in short} == set(range(len(spans)))
    assert len(short) == dynamic_passes
    # A unit with no room for text is not encoded.
    assert prompt_warm_walk([(alignment, cap), (cap + alignment, cap)], alignment, lengths=(cap,)) == [(0, cap)]


def test_a_32_tile_canvas_fills_the_4x32_decode_wave():
    wave_size = 128

    def tiles(length: int) -> int:
        return len(split_tiles(length, DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP, p.MINIMAX_H3_CANVAS_MULTIPLE)[1])

    counts = [tiles(height) * tiles(width) for height, width in policy.decodable_canvases()]
    assert max(count for count in counts if wave_size % count == 0) == 32


def test_caps_sum_fits_top_rung():
    caps = MiniMaxH3ArenaCaps()
    admissible = caps.prompt + caps.condition_video_rows + caps.audio_rows + caps.video_rows
    assert admissible <= MINIMAX_H3_BUCKET_LADDER[-1]


@pytest.mark.parametrize("ladder", [MINIMAX_H3_REF2VA_BUCKET_LADDER, MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8])
def test_ref2va_caps_sum_fits_top_ref2va_rung(ladder):
    caps = MiniMaxH3ArenaCaps.for_task("ref2va")
    admissible = caps.prompt + caps.condition_video_rows + caps.audio_rows + caps.video_rows + caps.condition_audio_rows
    assert admissible == 328480
    assert admissible <= ladder[-1] == 328704
    caps.validate()


def test_reference_patch_cap_is_nine_images_and_three_longest_videos_at_the_largest_block():
    assert policy.MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES == 4176
    assert policy.MINIMAX_H3_MAX_REFERENCE_PATCHES == 4176 * (9 + 3 * 16) == 238032
    largest_image_block = max(
        4 * (h // p.MINIMAX_H3_CANVAS_MULTIPLE) * (w // p.MINIMAX_H3_CANVAS_MULTIPLE)
        for canvas in policy.served_canvases()
        for h, w in policy.served_reference_image_sizes(*canvas)
    )
    assert largest_image_block == policy.MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES


def test_ref2va_condition_rows_cap_covers_nine_images_and_three_videos_at_the_largest_block():
    # A clip encodes 17n + 5 frames as 5n + 2 latent frames; the clips share the combined frame limit.
    max_video_latents = max(
        sum(5 * n + 2 for n in split)
        for count in range(1, policy.MINIMAX_H3_MAX_REFERENCE_VIDEOS + 1)
        for split in itertools.product(range(1, 22), repeat=count)
        if sum(17 * n + 5 for n in split) <= rp._REFERENCE_CLIPS_MAX_FRAMES
    )
    assert max_video_latents == 107
    tokens_per_block = policy.MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES // 4
    rows = (policy.MINIMAX_H3_MAX_REFERENCE_IMAGES + max_video_latents) * tokens_per_block
    assert rows == 121104 <= MiniMaxH3ArenaCaps.for_task("ref2va").condition_video_rows


def test_vision_patch_ladder_covers_every_ref2va_request():
    validate_bucket_ladder(MINIMAX_H3_VISION_PATCH_LADDER, 32 * 32)
    caps = MiniMaxH3ArenaCaps.for_task("ref2va")
    assert caps.prompt == 63488
    assert MINIMAX_H3_VISION_PATCH_LADDER[-1] == 238592
    assert MINIMAX_H3_VISION_PATCH_LADDER[-1] >= min(4 * caps.prompt, policy.MINIMAX_H3_MAX_REFERENCE_PATCHES)
    assert len(MINIMAX_H3_VISION_PATCH_LADDER) == 46


@pytest.mark.parametrize("canvas", policy.served_canvases())
def test_match_exceeds_the_target_canvas_area_by_at_most_one_rounding_step(canvas):
    height, width = canvas
    for source_height in range(256, 1025, 8):
        for source_width in range(max(256, source_height // 4), min(4096, 4 * source_height) + 1, 8):
            size = rp.resolve_reference_image_size(
                source_width, source_height, mode="match", target_width=width, target_height=height
            )
            # The unrounded size never exceeds the canvas area; rounding moves each axis by at most half a step.
            scale = min(1.0, math.sqrt(height * width / (source_width * source_height)))
            assert (source_height * scale) * (source_width * scale) <= height * width * (1 + 1e-12)
            half_step = p.MINIMAX_H3_CANVAS_MULTIPLE / 2
            assert abs(size[0] - source_height * scale) <= half_step, (source_width, source_height)
            assert abs(size[1] - source_width * scale) <= half_step, (source_width, source_height)
            if source_width == source_height:
                assert size[0] == size[1]


def _reference_match(width: int, height: int, target_width: int, target_height: int) -> tuple[int, int]:
    """sglang `match` (`reference_encoding.py:186-204`, `_nearest_multiple` at `:127-128`), which ComfyUI's
    `match` (`nodes_minimax_h3.py:318-324`) computes the same way."""
    scale = min(1.0, math.sqrt((target_width * target_height) / (width * height)))
    return max(32, round(height * scale / 32) * 32), max(32, round(width * scale / 32) * 32)


_KIT_IMAGES = {
    (690, 728): (736, 704),
    (782, 768): (768, 768),
    (375, 768): (768, 384),
    (732, 662): (672, 736),
    (593, 698): (704, 608),
    (646, 768): (768, 640),
}


@pytest.mark.parametrize("canvas", policy.served_canvases())
def test_match_equals_sglang_and_comfyui(canvas):
    height, width = canvas
    sources = [(560, 1843), *_KIT_IMAGES]
    sources += [(w, h) for h in range(256, 4097, 120) for w in range(max(256, h // 4), min(5760, 4 * h) + 1, 120)]
    for source in sources:
        got = rp.resolve_reference_image_size(*source, mode="match", target_width=width, target_height=height)
        assert got == _reference_match(*source, width, height), source


def test_match_keeps_kit_images_native_and_rounds_above_the_area():
    kwargs = dict(mode="match", target_width=1344, target_height=768)
    for source, expected in _KIT_IMAGES.items():
        assert rp.resolve_reference_image_size(*source, **kwargs) == expected
    assert rp.resolve_reference_image_size(512, 512, **kwargs) == (512, 512)
    assert rp.resolve_reference_image_size(560, 1843, **kwargs) == (1856, 576)


def test_match_keeps_a_minimum_side_reference_at_the_vae_tile():
    for height, width in policy.served_canvases():
        for source in ((256, 1024), (1024, 256), (256, 256)):
            size = rp.resolve_reference_image_size(*source, mode="match", target_width=width, target_height=height)
            assert min(size) >= DEFAULT_TILE_SIZE
            assert size == source[::-1]


def test_match_videos_take_their_own_aspect_canvas():
    assert rp.prepare_reference_frames(np.zeros((2, 1080, 1920, 3), np.uint8), 124).shape[1:3] == (768, 1344)
    references = [rp.MiniMaxH3Reference(video=np.zeros((48, 480, 480, 3), np.uint8), fps=24.0)]
    prepared, _ = R.prepare_references(
        references, 124, _AUDIO_RATE, reference_resize_mode="match", target_height=768, target_width=1344
    )
    assert prepared[0].frames.shape[1:3] == (768, 768)


@pytest.mark.parametrize("text,expected", [("16:9", (16, 9)), ("9:16", (9, 16)), ("1:1", (1, 1))])
def test_parse_aspect_ratio_published(text, expected):
    assert policy.minimax_h3_parse_aspect_ratio(text) == expected


def test_parse_aspect_ratio_accepts_x_and_slash():
    assert policy.minimax_h3_parse_aspect_ratio("16x9") == (16, 9)
    assert policy.minimax_h3_parse_aspect_ratio("16/9") == (16, 9)


def test_parse_aspect_ratio_rejects_unpublished_and_names_the_set(expect_error):
    with expect_error(ValueError, "is not served") as exc_info:
        policy.minimax_h3_parse_aspect_ratio("2:1")
    for width, height in policy.MINIMAX_H3_ASPECT_RATIOS:
        assert f"{width}:{height}" in str(exc_info.value)


def test_parse_aspect_ratio_rejects_malformed(expect_error):
    with expect_error(ValueError, "must look like"):
        policy.minimax_h3_parse_aspect_ratio("widescreen")


def test_num_inference_steps_fixed_at_fifty():
    assert policy.MINIMAX_H3_NUM_INFERENCE_STEPS == 50


def test_frames_are_aligned_tracks_encodable_counts():
    frames = policy.get_num_frames(policy.MINIMAX_H3_DEFAULT_DURATION_S)
    assert frames == 124
    assert policy.minimax_h3_frames_are_aligned(frames)
    assert not policy.minimax_h3_frames_are_aligned(120)


@pytest.mark.parametrize("num_frames", [96, 107, 124, 360, 362])
def test_validate_num_frames_accepts_served_lengths(num_frames):
    policy.validate_num_frames(num_frames)


@pytest.mark.parametrize("num_frames", [1, 90, 363, 720])
def test_validate_num_frames_rejects_unserved_lengths(num_frames, expect_error):
    with expect_error(ValueError, "served lengths are 107 to 362 frames"):
        policy.validate_num_frames(num_frames)


_KEYFRAME = Image.new("RGB", (1344, 768))
_TASK_INPUTS = {
    "t2va": {"image": None, "last_image": None},
    "fl2va": {"image": _KEYFRAME, "last_image": None},
    "fl2va_last_frame": {"image": None, "last_image": _KEYFRAME},
}
_REFERENCES = [rp.MiniMaxH3Reference(image=_KEYFRAME)]


def _request(**overrides):
    request = dict(
        image=None, last_image=None, references=None, aspect_ratio=(16, 9), height=None, width=None, num_frames=124
    )
    request.update(overrides)
    return request


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"num_frames": 96},
        {"num_frames": 362},
        {"image": _KEYFRAME, "aspect_ratio": None},
        {"references": _REFERENCES},
        {"references": _REFERENCES, "num_frames": None},
    ],
)
def test_validate_request_accepts_served_requests(overrides):
    policy.validate_request(**_request(**overrides))


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"num_frames": 90}, "served lengths are"),
        ({"references": _REFERENCES, "num_frames": 363}, "served lengths are"),
        ({"references": _REFERENCES, "aspect_ratio": (2, 1)}, "is not served for Ref2VA"),
        ({"references": _REFERENCES, "height": 770, "width": 1344}, "multiple of 32"),
        ({"references": _REFERENCES, "image": _KEYFRAME, "aspect_ratio": None}, "different tasks"),
    ],
)
def test_validate_request_rejects_unserved_requests(overrides, match, expect_error):
    with expect_error(ValueError, match):
        policy.validate_request(**_request(**overrides))


@pytest.mark.parametrize("aspect", policy.MINIMAX_H3_ASPECT_RATIOS)
def test_validate_t2va_accepts_served_ratios(aspect):
    policy.validate_input(**_TASK_INPUTS["t2va"], aspect_ratio=aspect, height=None, width=None)


@pytest.mark.parametrize("aspect", [(3, 2), (5, 2)])
def test_validate_t2va_rejects_unlisted_ratio(aspect, expect_error):
    with expect_error(ValueError, "is not served"):
        policy.validate_input(**_TASK_INPUTS["t2va"], aspect_ratio=aspect, height=None, width=None)


@pytest.mark.parametrize("aspect", policy.MINIMAX_H3_ASPECT_RATIOS)
def test_validate_ref2va_accepts_served_ratios(aspect):
    policy.validate_ref2va(aspect_ratio=aspect, height=None, width=None)


@pytest.mark.parametrize("aspect", [(3, 2), (2, 1)])
def test_validate_ref2va_rejects_unlisted_ratio(aspect, expect_error):
    with expect_error(ValueError, "is not served for Ref2VA"):
        policy.validate_ref2va(aspect_ratio=aspect, height=None, width=None)


def test_validate_ref2va_ignores_aspect_ratio_with_explicit_canvas():
    policy.validate_ref2va(aspect_ratio=(2, 1), height=768, width=1344)


@pytest.mark.parametrize(
    "height, width, match",
    [
        (770, 1344, "multiple of 32"),
        (2048, 2048, "area cap"),
        (384, 1600, "1:4 to 4:1"),
    ],
)
def test_validate_ref2va_rejects_bad_explicit_canvas(height, width, match, expect_error):
    with expect_error(ValueError, match):
        policy.validate_ref2va(aspect_ratio=(16, 9), height=height, width=width)


_KEYFRAME_ASPECT_RATIO_ERROR = "aspect_ratio must not be set with a keyframe; the output follows the keyframe's shape"


@pytest.mark.parametrize("task", ["fl2va", "fl2va_last_frame"])
def test_validate_fl2va_rejects_aspect_ratio(task, expect_error):
    with expect_error(ValueError, re.escape(_KEYFRAME_ASPECT_RATIO_ERROR)):
        policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=(16, 9), height=None, width=None)


@pytest.mark.parametrize("task", list(_TASK_INPUTS))
def test_validate_accepts_no_aspect_ratio(task):
    policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=None, height=None, width=None)


@pytest.mark.parametrize("task", list(_TASK_INPUTS))
def test_validate_accepts_explicit_canvas(task):
    aspect = (3, 2) if task == "t2va" else None
    policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=aspect, height=768, width=1344)


@pytest.mark.parametrize("task", list(_TASK_INPUTS))
@pytest.mark.parametrize(
    "height, width, match",
    [
        (768, None, "both height and width"),
        (None, 1344, "both height and width"),
        (770, 1344, "multiple of 32"),
        (2048, 2048, "area cap"),
        (384, 1600, "1:4 to 4:1"),
    ],
)
def test_validate_rejects_bad_explicit_canvas(task, height, width, match, expect_error):
    with expect_error(ValueError, match):
        policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=None, height=height, width=width)


@pytest.mark.parametrize("slot", ["image", "last_image"])
@pytest.mark.parametrize("size", [(1024, 256), (256, 1024), (5760, 1440)])
def test_validate_fl2va_accepts_keyframe_in_ratio_range(slot, size):
    inputs = {"image": _KEYFRAME, "last_image": None, slot: Image.new("L", size)}
    policy.validate_input(**inputs, aspect_ratio=None, height=None, width=None)


@pytest.mark.parametrize("slot", ["image", "last_image"])
@pytest.mark.parametrize("size", [(1025, 256), (256, 1025)])
def test_validate_fl2va_rejects_keyframe_outside_ratio_range(slot, size, expect_error):
    inputs = {"image": _KEYFRAME, "last_image": None, slot: Image.new("L", size)}
    with expect_error(ValueError, f"{slot} is .*aspect ratio must be"):
        policy.validate_input(**inputs, aspect_ratio=None, height=None, width=None)


@pytest.mark.parametrize("slot", ["image", "last_image"])
@pytest.mark.parametrize("size", [(200, 200), (6000, 1500)])
def test_validate_fl2va_rejects_keyframe_outside_side_limits(slot, size, expect_error):
    inputs = {"image": _KEYFRAME, "last_image": None, slot: Image.new("L", size)}
    with expect_error(ValueError, f"{slot} is {size[0]}×{size[1]}; each side must be from 256 to 5760 px"):
        policy.validate_input(**inputs, aspect_ratio=None, height=None, width=None)


def _admission(**overrides):
    request = dict(aspect_ratio=None, duration_s=None, height=None, width=None)
    request.update(overrides)
    return request


def _ref(kind, name="references[0]", **fields):
    return policy.MiniMaxH3ReferenceInfo(name=name, kind=kind, **fields)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"aspect_ratio": "16:9"},
        {"aspect_ratio": "9:16", "duration_s": 15},
        {"duration_s": 4.0},
        {"height": 768, "width": 1344, "aspect_ratio": "16:9"},
        {"height": 384, "width": 1536},
        {"keyframe_sizes": {"image": (1024, 768)}},
        {"keyframe_sizes": {"image_prompts[0]": (1024, 256)}},
        {"keyframe_sizes": {"image": (256, 1024), "last_image": (5760, 1440)}},
        {"references": [_ref("image", size=(4000, 1000))]},
        {"references": [_ref("image", size=(256, 1024)), _ref("video", "references[1]", size=(256, 256), fps=24.0)]},
        {"references": [_ref("video", size=(1280, 720), fps=30.0, audio_channels=2), _ref("audio", audio_channels=1)]},
        {"references": [_ref("image")] * 9 + [_ref("video", size=(1280, 720), fps=24.0)] * 3},
    ],
)
def test_admit_request_accepts_served_requests(overrides):
    policy.admit_request(**_admission(**overrides))


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"aspect_ratio": "2:1"}, "is not served"),
        ({"aspect_ratio": "wide"}, "must look like"),
        ({"aspect_ratio": "2:1", "height": 768, "width": 1344}, "is not served"),
        ({"duration_s": 3}, "whole number of seconds from 4 to 15"),
        ({"duration_s": 16}, "whole number"),
        ({"duration_s": 5.5}, "whole number"),
        ({"height": 768}, "both height and width"),
        ({"width": 1344}, "both height and width"),
        ({"height": 770, "width": 1344}, "multiple of 32"),
        ({"height": 2048, "width": 2048}, "area cap"),
        ({"height": 384, "width": 1600}, "1:4 to 4:1"),
        ({"keyframe_sizes": {"image_prompts[1]": (1025, 256)}}, r"image_prompts\[1\] is .*aspect ratio"),
        ({"keyframe_sizes": {"image": (200, 200)}}, "image is 200×200; each side must be from 256 to 5760 px"),
        ({"keyframe_sizes": {"image": (6000, 1500)}}, "image is 6000×1500; each side must be from 256 to 5760 px"),
        ({"references": [_ref("image", "references.images[2]", size=(4001, 1000))]}, r"references.images\[2\] must be"),
        ({"references": [_ref("video", size=(100, 401), fps=24.0)]}, "within 1:4 and 4:1"),
        (
            {"references": [_ref("image", size=(200, 400))]},
            "references.0. is 200×400; each side must be from 256 to 5760 px",
        ),
        (
            {"references": [_ref("image", size=(32, 32))]},
            "references.0. is 32×32; each side must be from 256 to 5760 px",
        ),
        ({"references": [_ref("image", size=(5800, 1600))]}, "each side must be from 256 to 5760 px"),
        ({"references": [_ref("video", size=(200, 400), fps=24.0)]}, "each side must be from 256 to 5760 px"),
        ({"references": [_ref("video")]}, "reports no frame rate"),
        ({"references": [_ref("video", fps=0.0)]}, "reports no frame rate"),
        ({"references": [_ref("image"), _ref("audio")]}, "has no audio stream"),
        ({"references": [_ref("image"), _ref("audio", audio_channels=6)]}, "6 audio channels"),
        ({"references": [_ref("video", fps=24.0, audio_channels=0)]}, "mono or stereo"),
        ({"references": []}, "at least one reference"),
        ({"references": [_ref("image")] * 10}, "at most 9 image references"),
        ({"references": [_ref("video", fps=24.0)] * 4}, "at most 3 video references"),
        (
            {"references": [_ref("image")] * 9 + [_ref("video", fps=24.0)] * 3 + [_ref("audio", audio_channels=1)]},
            "at most 12 references",
        ),
        ({"references": [_ref("audio", audio_channels=1)]}, "paired with at least one image or video"),
        (
            {"references": [_ref("image")], "keyframe_sizes": {"image_prompts[0]": (1024, 576)}},
            "references .* and keyframes .* are different tasks",
        ),
    ],
)
def test_admit_request_rejects_unserved_requests(overrides, match, expect_error):
    with expect_error(ValueError, match):
        policy.admit_request(**_admission(**overrides))


@pytest.mark.parametrize(
    "aspect_ratio, message",
    [("16:9", _KEYFRAME_ASPECT_RATIO_ERROR), ("wide", "aspect_ratio must look like 'W:H'")],
)
def test_admit_request_rejects_aspect_ratio_with_keyframe(aspect_ratio, message, expect_error):
    with expect_error(policy.MiniMaxH3AdmissionError, re.escape(message)) as info:
        policy.admit_request(**_admission(aspect_ratio=aspect_ratio, keyframe_sizes={"image": (1024, 768)}))
    assert len(info.value.errors) == 1


def test_admit_request_collects_every_error(expect_error):
    bad = (5000, 1000)
    references = [_ref("image", f"images[{i}]", size=bad if i in (1, 3) else (1024, 1024)) for i in range(10)]
    references.append(_ref("video", "videos[0]", size=(1280, 720), fps=24.0, duration_s=1.0))
    with expect_error(policy.MiniMaxH3AdmissionError, "at most 9 image references") as info:
        policy.admit_request(**_admission(references=references))
    errors = info.value.errors
    assert [name for name, _ in errors] == [None, "images[1]", "images[3]", "videos[0]"]
    assert "at most 9 image references" in errors[0][1]
    assert all("within 1:4 and 4:1" in message for _, message in errors[1:3])
    assert errors[3][1] == "videos[0] is 1 s; each clip must be 2 to 15 s"
    assert str(info.value) == "; ".join(message for _, message in errors)


def _video(name="videos[0]", duration_s=5.0, size=(1280, 720), audio_channels=2):
    return _ref("video", name, size=size, fps=24.0, audio_channels=audio_channels, duration_s=duration_s)


def _audio(name="audios[0]", duration_s=5.0, audio_channels=2):
    return _ref("audio", name, audio_channels=audio_channels, duration_s=duration_s)


@pytest.mark.parametrize(
    "clips, errors",
    [
        ([_video(), _video("videos[1]", 10.0, audio_channels=None), _audio(duration_s=10.0, audio_channels=1)], []),
        ([_video(duration_s=1.5)], [("videos[0]", "videos[0] is 1.5 s; each clip must be 2 to 15 s")]),
        (
            [_audio(duration_s=16.0)],
            [
                (None, "with the videos' soundtracks, 16 s of audio together; at most 15 s"),
                ("audios[0]", "audios[0] is 16 s; each clip must be 2 to 15 s"),
            ],
        ),
        (
            [_video(), _audio(duration_s=11.0)],
            [(None, "with the videos' soundtracks, 16 s of audio together; at most 15 s")],
        ),
        (
            [_video(f"videos[{i}]", 3.0) for i in range(3)] + [_audio(duration_s=3.0)],
            [(None, "with the videos' soundtracks, 4 audio references; at most 3")],
        ),
        ([_video(duration_s=8.0), _video("videos[1]", 8.0)], [(None, "the clips are 16 s together; at most 15 s")]),
        ([_video(duration_s=362 / 24)], []),
        ([_video(duration_s=7.5), _video("videos[1]", 7.5)], []),
        (
            [_video(duration_s=15.2)],
            [
                (None, "the clips are 15.2 s together; at most 15 s"),
                ("videos[0]", "videos[0] is 15.2 s; each clip must be 2 to 15 s"),
            ],
        ),
        ([_video(size=None)], [("videos[0]", "videos[0] has no video stream")]),
    ],
)
def test_admit_request_reference_clip_limits(clips, errors, expect_error):
    references = [_ref("image", "images[0]", size=(1024, 1024)), *clips]
    if not errors:
        policy.admit_request(**_admission(references=references))
        return
    with expect_error(policy.MiniMaxH3AdmissionError, re.escape(errors[0][1])) as info:
        policy.admit_request(**_admission(references=references))
    assert info.value.errors == errors


_AUDIO_RATE = 32000


def _video_reference(seconds: float, with_audio: bool, side: int = 256) -> rp.MiniMaxH3Reference:
    frames = np.broadcast_to(np.zeros((1, side, side, 3), np.uint8), (round(seconds * p.MINIMAX_H3_FPS), side, side, 3))
    audio = torch.zeros(2, round(seconds * _AUDIO_RATE)) if with_audio else None
    return rp.MiniMaxH3Reference(video=frames, audio=audio, sample_rate=_AUDIO_RATE if with_audio else None)


def _audio_reference(seconds: float) -> rp.MiniMaxH3Reference:
    return rp.MiniMaxH3Reference(audio=torch.zeros(2, round(seconds * _AUDIO_RATE)), sample_rate=_AUDIO_RATE)


def test_check_references_rejects_a_short_video(expect_error):
    with expect_error(ValueError, r"references\[0\] is 1 s; each clip must be 2 to 15 s"):
        R.check_references([_video_reference(1.0, with_audio=False)])


def test_check_references_accepts_a_generated_15_s_video():
    assert R.check_references([_video_reference(362 / 24, with_audio=True)]) == ["video"]


def test_check_references_counts_soundtracks_as_audio(expect_error):
    references = [_video_reference(3.0, with_audio=True)] * 2 + [_audio_reference(3.0)] * 2
    with expect_error(ValueError, "with the videos' soundtracks, 4 audio references; at most 3"):
        R.check_references(references)


def test_check_references_accepts_silent_videos_with_three_audios():
    references = [_video_reference(5.0, with_audio=False)] * 3 + [_audio_reference(5.0)] * 3
    assert R.check_references(references) == ["video"] * 3 + ["audio"] * 3


@pytest.mark.parametrize(
    "reference, size",
    [
        (rp.MiniMaxH3Reference(image=Image.new("RGB", (200, 400))), "200×400"),
        (rp.MiniMaxH3Reference(image=np.zeros((32, 32, 3), np.uint8)), "32×32"),
        (rp.MiniMaxH3Reference(image=torch.zeros(3, 800, 200)), "200×800"),
        (_video_reference(3.0, with_audio=False, side=200), "200×200"),
    ],
)
def test_check_references_rejects_a_side_below_256(reference, size, expect_error):
    with expect_error(ValueError, rf"references\[0\] is {size}; each side must be from 256 to 5760 px"):
        R.check_references([reference])


def test_check_references_accepts_minimum_side_references():
    image = rp.MiniMaxH3Reference(image=Image.new("RGB", (256, 1024)))
    assert R.check_references([image, _video_reference(3.0, with_audio=False)]) == ["image", "video"]

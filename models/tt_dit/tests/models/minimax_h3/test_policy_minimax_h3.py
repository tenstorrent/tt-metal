# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for the MiniMax-H3 serving policy: the served envelope must resolve to geometry
the pipeline can pack, and the text budget must sit exactly inside the prompt arena cap."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import ttnn

from ....encoders.qwen3vl.model_qwen3vl import dynamic_length_warm_rows, prompt_warm_walk
from ....layers import linear as linear_layer
from ....models.audio_vae.minimax_h3 import encoder_minimax_h3_audio as audio_encoder
from ....models.vae.minimax_h3.vae_minimax_h3 import (
    DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE,
    MiniMaxH3Vae,
    MiniMaxH3VaeConfig,
    split_tiles,
)
from ....pipelines.minimax_h3 import packing as p
from ....pipelines.minimax_h3 import packing_ref2va as rp
from ....pipelines.minimax_h3 import policy, references
from ....pipelines.minimax_h3.pipeline_minimax_h3 import (
    MINIMAX_H3_BUCKET_LADDER,
    MINIMAX_H3_REF2VA_BUCKET_LADDER,
    MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8,
    MINIMAX_H3_REF2VA_PRESENTATION_RUNGS,
    MINIMAX_H3_VISION_PATCH_LADDER,
    MiniMaxH3ArenaCaps,
    MiniMaxH3Pipeline,
    ref2va_presentation_ladder,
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


@pytest.mark.parametrize(
    ("seq_len", "rung"),
    [
        (211183, 212992),  # 13 s 1344x768 with a full-length video + audio reference, as served
        (212887, 212992),  # that request with the largest reference and the longest prompt
        (212993, 240640),
    ],
)
def test_ref2va_4x8_rung_for_a_13s_clip_with_a_full_length_reference(seq_len, rung):
    assert select_bucket(seq_len, MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8) == rung


def test_ref2va_presentation_ladder_pad_to_rung(monkeypatch, expect_error):
    caps = MiniMaxH3ArenaCaps.for_task("ref2va")
    monkeypatch.delenv("MINIMAX_H3_REF2VA_PROMPT_SIZES", raising=False)
    ladder = ref2va_presentation_ladder(caps.prompt, 256)
    assert ladder == (*MINIMAX_H3_REF2VA_PRESENTATION_RUNGS, caps.prompt)
    assert ladder[-1] == caps.prompt
    assert all(rung % 1024 == 0 for rung in ladder)
    assert list(ladder) == sorted(set(ladder))
    for seq_len in range(1, ladder[-1] + 1):
        assert select_bucket(seq_len, ladder) == min(rung for rung in ladder if rung >= seq_len)
    with expect_error(ValueError, "exceeds the top bucket"):
        select_bucket(ladder[-1] + 1, ladder)


def test_ref2va_prompt_sizes_are_added_to_the_ladder(monkeypatch, expect_error):
    monkeypatch.setenv("MINIMAX_H3_REF2VA_PROMPT_SIZES", "3072, 2560,4096,61440")
    ladder = ref2va_presentation_ladder(61440, 256)
    assert ladder == (1024, 2560, 3072, 4096, 8192, 16384, 32768, 61440)
    assert [select_bucket(n, ladder) for n in (1024, 1025, 2561, 3073)] == [1024, 2560, 3072, 4096]
    for bad in ("2500", "0", "512", "-256", "2560,", "big"):
        monkeypatch.setenv("MINIMAX_H3_REF2VA_PROMPT_SIZES", bad)
        with expect_error(ValueError, "MINIMAX_H3_REF2VA_PROMPT_SIZES"):
            ref2va_presentation_ladder(61440, 256)


@pytest.mark.parametrize("num_frames,expected", [(1, 5), (5, 5), (6, 22), (22, 22), (120, 124), (192, 192)])
def test_align_num_frames(num_frames, expected):
    assert policy.align_num_frames(num_frames) == expected


@pytest.mark.parametrize("duration_s,expected", [(4, 107), (4.5, 124), (5, 124), (10, 243), (15, 362)])
def test_get_num_frames(duration_s, expected):
    assert policy.get_num_frames(duration_s) == expected


def test_step_cache_default_is_the_listed_weights_at_their_checked_lengths(monkeypatch, tmp_path):
    """On where nothing is set only for the text-only request of listed weights at 50 steps and a listed length, on
    the bucketed untraced single-host denoise: not for the base model at 6 s, another transformer file, an adapter
    pipeline (a subclass), the reference weights, a keyframe request of weights the image table does not list, a
    request with a last frame, a traced, dynamic-length or multi-host denoise, another step count or another length.
    Warmup hands it to every run of such a pipeline, of weights either table lists."""
    # `ttnn.using_distributed_env` opens the cluster, and this test runs with no device.
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: False)

    class Adapter(MiniMaxH3Pipeline):
        pass

    def default(cls=MiniMaxH3Pipeline, *, seconds=6, steps=50, anchors=(), warming=False, **attributes):
        pipeline = cls.__new__(cls)
        pipeline.transformer_file, pipeline.trace_denoise, pipeline.dynamic_length = None, False, False
        pipeline.task, pipeline._warming = "t2va", warming
        for name, value in attributes.items():
            setattr(pipeline, name, value)
        frames = p.video_latent_num_frames(policy.get_num_frames(seconds))
        return pipeline._step_cache_default(steps, frames, keyframe_anchors=anchors)

    # A transformer file is known by its header's digest, never by its name.
    other, mystic_full = tmp_path / "v1nm.safetensors", tmp_path / "renamed.safetensors"
    other.write_bytes((2).to_bytes(8, "little") + b"{}")
    mystic_full.write_bytes((2).to_bytes(8, "little") + b"[]")
    image_only = tmp_path / "image-only.safetensors"
    image_only.write_bytes((3).to_bytes(8, "little") + b"[1]")
    listed = policy.MINIMAX_H3_STEP_CACHE_DEFAULTS[policy.EROS_MAX_V1_MYSTIC_FULL]
    monkeypatch.setitem(policy.MINIMAX_H3_STEP_CACHE_DEFAULTS, hashlib.sha256(b"[]").hexdigest(), listed)

    # The base model is listed at 10 s only. An unlisted file runs every step, in warm-up too.
    assert default() == ""
    assert default(seconds=10) == "0.06276"
    assert default(seconds=10, anchors=("first",)) == ""
    assert default(warming=True) == "0.06276"
    assert default(transformer_file=other) == ""
    assert default(seconds=5, steps=2, anchors=("first",), warming=True, transformer_file=other) == ""
    # Mystic Full, listed weights.
    assert listed == {p.video_latent_num_frames(policy.get_num_frames(6)): "0.06276"}
    assert default(transformer_file=mystic_full) == "0.06276"
    assert default(transformer_file=mystic_full, anchors=("first",)) == ""
    assert default(transformer_file=mystic_full, seconds=15) == ""
    assert default(transformer_file=mystic_full, steps=8) == ""
    assert default(transformer_file=mystic_full, task="ref2va") == ""
    assert default(transformer_file=mystic_full, trace_denoise=True) == ""
    assert default(transformer_file=mystic_full, dynamic_length=True) == ""
    assert default(Adapter, transformer_file=mystic_full) == ""
    assert default(transformer_file=mystic_full, seconds=5, steps=2, anchors=("first",), warming=True) == "0.06276"
    assert default(transformer_file=mystic_full, warming=True, dynamic_length=True) == ""
    # Its 0.25 fuse is listed the same, for text requests only.
    assert policy.MINIMAX_H3_STEP_CACHE_DEFAULTS[policy.EROS_MAX_V1_MYSTIC_FULL_025] == listed
    # 10Eros-Max Non-Turbo is listed with the same length and value, for its keyframe requests too.
    assert policy.MINIMAX_H3_STEP_CACHE_DEFAULTS[policy.EROS_MAX_V1_NON_TURBO] == listed
    assert policy.MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS == {policy.EROS_MAX_V1_NON_TURBO: listed}
    monkeypatch.setitem(policy.MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS, hashlib.sha256(b"[]").hexdigest(), listed)
    assert default(transformer_file=mystic_full, anchors=("first",)) == "0.06276"
    assert default(transformer_file=mystic_full, anchors=("first",), seconds=10) == ""
    assert default(transformer_file=mystic_full, anchors=("first",), steps=8) == ""
    assert default(transformer_file=mystic_full, anchors=("first",), task="ref2va") == ""
    assert default(Adapter, transformer_file=mystic_full, anchors=("first",)) == ""
    assert default(anchors=("first",)) == ""
    # The image entries were judged with a start frame only: a last frame, alone or beside a first frame, stays off.
    assert default(transformer_file=mystic_full, anchors=("last",)) == ""
    assert default(transformer_file=mystic_full, anchors=("first", "last")) == ""
    # Warmup reads the image table too: weights only it lists.
    monkeypatch.setitem(policy.MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS, hashlib.sha256(b"[1]").hexdigest(), listed)
    assert default(transformer_file=image_only) == ""
    assert default(transformer_file=image_only, anchors=("first",)) == "0.06276"
    assert default(transformer_file=image_only, seconds=5, steps=2, warming=True) == "0.06276"
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: True)
    assert default(transformer_file=mystic_full) == ""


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


def test_ref2va_caps_sum_fits_top_ref2va_rung():
    caps = MiniMaxH3ArenaCaps.for_task("ref2va")
    admissible = caps.prompt + caps.condition_video_rows + caps.audio_rows + caps.video_rows + caps.condition_audio_rows
    assert admissible <= MINIMAX_H3_REF2VA_BUCKET_LADDER[-1]
    caps.validate()


def test_reference_patch_cap_is_nine_images_and_three_longest_videos_at_the_area_cap():
    assert policy.MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES == 4032
    assert policy.MINIMAX_H3_MAX_REFERENCE_PATCHES == 4032 * (9 + 3 * 16) == 229824


def test_vision_patch_ladder_covers_every_ref2va_request():
    validate_bucket_ladder(MINIMAX_H3_VISION_PATCH_LADDER, 32 * 32)
    caps = MiniMaxH3ArenaCaps.for_task("ref2va")
    assert MINIMAX_H3_VISION_PATCH_LADDER[-1] >= min(4 * caps.prompt, policy.MINIMAX_H3_MAX_REFERENCE_PATCHES)
    smallest_block = min(
        4 * (h // p.MINIMAX_H3_CANVAS_MULTIPLE) * (w // p.MINIMAX_H3_CANVAS_MULTIPLE)
        for canvas in policy.served_canvases()
        for h, w in policy.served_reference_image_sizes(*canvas)
    )
    assert MINIMAX_H3_VISION_PATCH_LADDER[0] - 1024 < smallest_block <= MINIMAX_H3_VISION_PATCH_LADDER[0]


@pytest.mark.parametrize("canvas", policy.served_canvases())
def test_match_never_exceeds_the_target_canvas_area(canvas):
    height, width = canvas
    for source_height in range(256, 1025, 8):
        for source_width in range(max(256, source_height // 4), min(4096, 4 * source_height) + 1, 8):
            size = rp.resolve_reference_image_size(
                source_width, source_height, mode="match", target_width=width, target_height=height
            )
            assert size[0] * size[1] <= height * width, (source_width, source_height)
            if source_width == source_height:
                assert size[0] == size[1]


def test_allow_align_above_area_restores_rounding_up():
    kwargs = dict(mode="match", target_width=1344, target_height=768)
    assert rp.resolve_reference_image_size(560, 1843, **kwargs) == (1824, 544)
    assert rp.resolve_reference_image_size(560, 1843, allow_align_above_area=True, **kwargs) == (1856, 576)


@pytest.mark.parametrize(("source_width", "source_height"), [(1920, 1080), (640, 360), (720, 1280), (1344, 768)])
def test_prepare_reference_frames_resize_gives_the_one_thread_loop_array(source_width, source_height):
    """The threaded resize is the plain per-frame LANCZOS loop, frame for frame and in order."""
    kwargs = dict(mode="match", target_width=1344, target_height=768)
    rng = np.random.default_rng(source_width)
    num_frames = int(rng.integers(5, 10))
    frames = rng.integers(0, 256, (num_frames, source_height, source_width, 3), dtype=np.uint8)
    prepared = rp.prepare_reference_frames(frames, num_frames, **kwargs)

    height, width = rp.resolve_reference_image_size(source_width, source_height, **kwargs)
    if (source_height, source_width) == (height, width):
        assert np.shares_memory(prepared, frames) and np.array_equal(prepared, frames)
        return
    one_thread = np.stack(
        [np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS)) for frame in frames]
    )
    assert prepared.dtype == one_thread.dtype == np.uint8
    assert prepared.shape == one_thread.shape == (num_frames, height, width, 3)
    assert np.array_equal(prepared, one_thread)


class _ReferenceEncoders:
    """Stand-in encoders that list their calls. What they return follows the values of what they are given."""

    def __init__(self):
        self.calls = []

    @staticmethod
    def _moments(pixels):
        base = torch.nn.functional.avg_pool2d(pixels[0, :, 0].float(), 8).mean(0) / 255
        return torch.stack([base * (channel + 1) for channel in range(8)])[None, :, None]

    def clip(self, pixels):
        self.calls.append("clip")
        return self._moments(pixels)

    def clips(self, pixels):
        self.calls.append(f"clips:{len(pixels)}")
        return [self._moments(p) for p in pixels]

    def audio(self, waveform):
        self.calls.append("audio")
        return waveform.reshape(2, -1, references.MINIMAX_H3_AUDIO_HOP).mean(-1)[:, None].repeat(1, 32, 1)

    def encode(self, prepared, **kwargs):
        rows = references.encode_references(
            prepared,
            encode_clip=self.clip,
            encode_video=None,
            encode_audio=self.audio,
            latents_mean=[0.1] * 4,
            latents_std=[2.0] * 4,
            audio_latents_mean=[0.1] * 32,
            audio_latents_std=[2.0] * 32,
            raw_pixels=True,
            **kwargs,
        )
        geometry = [(r.num_latent_frames, r.latent_height, r.latent_width, r.num_audio_latents) for r in prepared]
        return rows, geometry


def _stand_in_references(seed, changed=False):
    """A soundtrack and three pictures, the last a repeat of the first. `changed` moves one sample and one pixel."""
    rng = np.random.default_rng(seed)
    waveform = torch.from_numpy(rng.standard_normal((2, 4000), dtype=np.float32))
    pictures = rng.integers(0, 256, (2, 32, 48, 3), dtype=np.uint8)
    if changed:
        waveform[1, -1] += 1
        pictures[1, 0, 0, 0] ^= 1
    return [
        rp.MiniMaxH3PreparedReference(kind="audio", has_audio=True, waveform=waveform),
        *(rp.MiniMaxH3PreparedReference(kind="image", image=Image.fromarray(pictures[i])) for i in (0, 1, 0)),
    ]


def _same_rows(got, want):
    return got[1] == want[1] and all(torch.equal(g, w) for g, w in zip(got[0], want[0], strict=True))


def test_encode_references_kept_rows_are_the_rows_of_a_fresh_encode():
    """A reference that is kept is not encoded again and gives the rows and geometry of its own encode, and a
    changed one is encoded. The pictures to encode go to `encode_clips` together, a repeated one once."""
    encoders, kept = _ReferenceEncoders(), {}
    encoders.encode(_stand_in_references(0), encode_clips=encoders.clips, kept=kept)
    assert encoders.calls == ["clips:2", "audio"]

    encoders.calls.clear()
    again = encoders.encode(_stand_in_references(0), encode_clips=encoders.clips, kept=kept)
    assert encoders.calls == []
    # Against the encode with nothing kept, one `encode_clip` a picture.
    assert _same_rows(again, _ReferenceEncoders().encode(_stand_in_references(0)))
    assert not any(rows.data_ptr() == value[0].data_ptr() for rows in again[0] for value in kept.values())

    changed = encoders.encode(_stand_in_references(0, changed=True), encode_clips=encoders.clips, kept=kept)
    assert encoders.calls == ["clips:1", "audio"]
    assert _same_rows(changed, _ReferenceEncoders().encode(_stand_in_references(0, changed=True)))
    assert not _same_rows(changed, again)


def test_encode_references_keeps_the_most_recent_rows_up_to_its_bound():
    """`kept` never holds more than `MINIMAX_H3_REFERENCE_ROWS_KEPT` entries: the ones used longest ago go."""
    encoders, kept = _ReferenceEncoders(), {}
    for seed in range(1, references.MINIMAX_H3_REFERENCE_ROWS_KEPT):
        encoders.encode(_stand_in_references(0), kept=kept)
        encoders.encode(_stand_in_references(seed), kept=kept)
        assert len(kept) <= references.MINIMAX_H3_REFERENCE_ROWS_KEPT
    # Used in every round, so still kept; the first other request is long gone.
    assert encoders.calls.count("audio") == references.MINIMAX_H3_REFERENCE_ROWS_KEPT
    encoders.calls.clear()
    encoders.encode(_stand_in_references(0), kept=kept)
    assert encoders.calls == []
    encoders.encode(_stand_in_references(1), kept=kept)
    assert encoders.calls == ["clip", "clip", "audio"]


class _VoiceEncoder(torch.nn.Module):
    """Two convs with a bias, as the audio encoder has many: rows near a waveform's end depend on what follows it.
    With `pad_samples` it runs as the device encoder does, at that one length with the pad set to zero after each
    conv, and returns the rows of the waveform's own length."""

    def __init__(self, channels: int, pad_samples: int = 0):
        super().__init__()
        hop = references.MINIMAX_H3_AUDIO_HOP
        torch.manual_seed(0)
        self.convs = torch.nn.ModuleList(
            [torch.nn.Conv1d(1, 2, 7, padding=3), torch.nn.Conv1d(2, channels, 2 * hop, stride=hop, padding=hop // 2)]
        ).requires_grad_(False)
        self.pad_samples, self.seen = pad_samples, []

    def forward(self, waveform):
        self.seen.append(waveform.shape[-1])
        own = waveform.shape[-1]
        x = torch.nn.functional.pad(waveform, (0, max(self.pad_samples - own, 0)))
        for conv in self.convs:
            x = conv(x)
            own = own // conv.stride[0]
            x[..., own:] = 0
        return x[..., :own]


def _encode_voice(waveform, encoder, **kwargs):
    voice = rp.MiniMaxH3PreparedReference(kind="audio", has_audio=True, waveform=waveform)
    channels = encoder.convs[-1].out_channels
    _, rows = references.encode_references(
        [voice],
        encode_clip=None,
        encode_video=None,
        encode_audio=encoder,
        latents_mean=[0.0],
        latents_std=[1.0],
        audio_latents_mean=[0.0] * channels,
        audio_latents_std=[1.0] * channels,
        audio_latent_channels=channels,
        **kwargs,
    )
    return rows, voice.num_audio_latents


_VOICE_HOPS = references.MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS
_VOICE_MAX = _VOICE_HOPS * references.MINIMAX_H3_AUDIO_HOP


@pytest.mark.parametrize("samples", [204000, 203999, 204001, 165333, 1, 799, 800, 801, _VOICE_MAX])
def test_encode_references_voice_rows_by_pad_policy(samples):
    """By default the voice goes to the encoder padded to 604 hops, as it always has. With the pad off (Flash) its
    rows are those of an encode at its own length, zero-padded to a whole hop as the audio VAE's own `encode` pads
    it, and the device encoder's way (604 hops, the pad set to zero after each conv) gives those same rows."""
    hop, channels = references.MINIMAX_H3_AUDIO_HOP, 4
    waveform = torch.randn(2, samples, generator=torch.Generator().manual_seed(samples))
    hops = -(-samples // hop)
    plain = _VoiceEncoder(channels)

    def expected(padded):  # every row of its own length, the whole left channel then the whole right one
        return plain(padded[:, None])[..., :hops].transpose(1, 2).reshape(2 * hops, channels)

    at_max = expected(torch.nn.functional.pad(waveform, (0, _VOICE_MAX - samples)))
    at_own = expected(torch.nn.functional.pad(waveform, (0, hops * hop - samples)))

    encoder = _VoiceEncoder(channels)
    assert torch.equal(_encode_voice(waveform, encoder)[0], at_max)
    rows, num_latents = _encode_voice(waveform, encoder, audio_pad_to_max_duration=False)
    assert encoder.seen == [_VOICE_MAX, hops * hop] and num_latents == hops
    assert torch.equal(rows, at_own)
    assert (samples == _VOICE_MAX) == torch.equal(at_own[-1], at_max[-1]), "the pad to 604 hops changes the last row"

    one_shape = _VoiceEncoder(channels, pad_samples=_VOICE_MAX)
    rows, _ = _encode_voice(waveform, one_shape, audio_pad_to_max_duration=False)
    torch.testing.assert_close(rows, at_own, rtol=0, atol=1e-4)


@pytest.mark.parametrize("samples", [0, _VOICE_MAX + 1])
def test_encode_references_refuses_an_empty_or_too_long_voice_at_its_own_length(samples, expect_error):
    with expect_error(AssertionError, "1 to 483200 are encoded"):
        _encode_voice(torch.zeros(2, samples), _VoiceEncoder(4), audio_pad_to_max_duration=False)


@pytest.mark.parametrize("parallel_config", [None, SimpleNamespace(factor=1, mesh_axis=1)])
def test_zero_tail_masks_an_encoder_that_is_not_t_sharded(parallel_config, monkeypatch):
    """With the voice encoder's split across chips off, the pad rows are zeroed all the same."""

    class Rows:
        def __init__(self, rows):
            self.rows, self.shape = rows, rows.shape

        def get_dtype(self):
            return "bf16"

    monkeypatch.setattr(audio_encoder.ttnn, "from_torch", lambda mask, **kwargs: (mask, kwargs["mesh_mapper"]))
    monkeypatch.setattr(audio_encoder.ttnn, "multiply", lambda x, mask: (x.rows * mask[0], mask[1]))
    cache = {}
    out, mapper = audio_encoder._zero_tail(
        Rows(torch.ones(2, 6, 3)), 2, mesh_device=None, parallel_config=parallel_config, cache=cache
    )
    assert mapper is None and out[:, :4].eq(1).all() and out[:, 4:].eq(0).all()
    assert list(cache) == [(6, 2, "bf16")]


def test_voice_encoder_proj_runs_one_matmul_program_at_a_short_and_a_long_row_count(monkeypatch):
    """`pre_block.proj` runs the 2D matmul with one configuration at 76 hops (96 rows) and at 604 (608 rows). Left to
    `Linear`, the short one takes the 1D program, and a voice at its own length differs from the fixed shape."""
    ran = []

    def linear_init(self, in_features, out_features, *, mesh_device, **kwargs):
        linear_layer.Module.__init__(self)
        self.weight = SimpleNamespace(data=SimpleNamespace(padded_shape=(in_features, out_features)))
        self.bias = self.compute_config = self.fused_activation_fn = self.activation_fn = None
        self.fuse_swiglu, self.mesh_device = False, mesh_device

    def op(name):
        return lambda *args, **kwargs: ran.append((name, kwargs.get("config")))

    monkeypatch.setattr(linear_layer.Linear, "__init__", linear_init)
    monkeypatch.setattr(ttnn, "linear", op("linear"))
    monkeypatch.setattr(ttnn.experimental, "minimal_matmul", op("minimal_matmul"))
    monkeypatch.setattr(ttnn, "add", lambda a, b: a)
    for name in ("LayerNorm", "MiniMaxH3AudioCausalAttention", "MiniMaxH3AudioGeGluMlp"):
        monkeypatch.setattr(audio_encoder, name, lambda *args, **kwargs: lambda x: x)
    mesh_device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: ttnn.CoreCoord(11, 10), get_num_devices=lambda: 32
    )

    block = audio_encoder.MiniMaxH3AudioAttnProjection(2048, 32, 8, mesh_device=mesh_device)
    for rows in (96, 608):
        block(SimpleNamespace(padded_shape=(1, rows, 2048)))
    assert [name for name, _ in ran] == ["minimal_matmul", "minimal_matmul"]
    assert isinstance(ran[0][1], ttnn.MinimalMatmulConfig) and ran[1][1] is ran[0][1]


def test_encode_references_keeps_a_voice_once_per_pad_policy():
    """A Flash pipeline adopts and releases a live base pipeline with its kept rows: neither reads the other's."""
    waveform, encoder, kept = torch.randn(2, 2000), _VoiceEncoder(4), {}
    base = _encode_voice(waveform, encoder, kept=kept)[0]
    flash = _encode_voice(waveform, encoder, kept=kept, audio_pad_to_max_duration=False)[0]
    assert encoder.seen == [_VOICE_MAX, 2400] and not torch.equal(base, flash)
    assert torch.equal(_encode_voice(waveform, encoder, kept=kept)[0], base)
    assert torch.equal(_encode_voice(waveform, encoder, kept=kept, audio_pad_to_max_duration=False)[0], flash)
    assert len(encoder.seen) == 2, "the kept rows of each policy were read, not encoded again"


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
        {"image": _KEYFRAME},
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
        ({"references": _REFERENCES, "image": _KEYFRAME}, "different tasks"),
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


@pytest.mark.parametrize("task", ["fl2va", "fl2va_last_frame"])
def test_validate_fl2va_ignores_aspect_ratio(task):
    policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=(3, 2), height=None, width=None)


@pytest.mark.parametrize("task", list(_TASK_INPUTS))
def test_validate_accepts_explicit_canvas(task):
    policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=(3, 2), height=768, width=1344)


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
        policy.validate_input(**_TASK_INPUTS[task], aspect_ratio=(16, 9), height=height, width=width)


@pytest.mark.parametrize("slot", ["image", "last_image"])
@pytest.mark.parametrize("size", [(64, 64), (8000, 3000), (1024, 256), (256, 1024)])
def test_validate_fl2va_accepts_keyframe_in_ratio_range(slot, size):
    inputs = {"image": _KEYFRAME, "last_image": None, slot: Image.new("L", size)}
    policy.validate_input(**inputs, aspect_ratio=(16, 9), height=None, width=None)


@pytest.mark.parametrize("slot", ["image", "last_image"])
@pytest.mark.parametrize("size", [(1025, 256), (256, 1025)])
def test_validate_fl2va_rejects_keyframe_outside_ratio_range(slot, size, expect_error):
    inputs = {"image": _KEYFRAME, "last_image": None, slot: Image.new("L", size)}
    with expect_error(ValueError, f"{slot} is .*aspect ratio must be"):
        policy.validate_input(**inputs, aspect_ratio=(16, 9), height=None, width=None)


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
        {"aspect_ratio": "9:16", "duration_s": 15},
        {"duration_s": 4.0},
        {"height": 768, "width": 1344, "aspect_ratio": "16:9"},
        {"height": 384, "width": 1536},
        {"keyframe_sizes": {"image_prompts[0]": (1024, 256)}},
        {"references": [_ref("image", size=(4000, 1000))]},
        {"references": [_ref("video", size=(1280, 720), fps=30.0, audio_channels=2), _ref("audio", audio_channels=1)]},
        {"references": [_ref("image")] * 9 + [_ref("video", fps=24.0)] * 3},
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
        ({"references": [_ref("image", "references.images[2]", size=(4001, 1000))]}, r"references.images\[2\] must be"),
        ({"references": [_ref("video", size=(100, 401), fps=24.0)]}, "within 1:4 and 4:1"),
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


def test_admit_request_collects_every_error(expect_error):
    bad = (5000, 1000)
    references = [_ref("image", f"images[{i}]", size=bad if i in (1, 3) else (1024, 1024)) for i in range(10)]
    with expect_error(policy.MiniMaxH3AdmissionError, "at most 9 image references") as info:
        policy.admit_request(**_admission(references=references))
    errors = info.value.errors
    assert [name for name, _ in errors] == [None, "images[1]", "images[3]"]
    assert "at most 9 image references" in errors[0][1]
    assert all("within 1:4 and 4:1" in message for _, message in errors[1:])
    assert str(info.value) == "; ".join(message for _, message in errors)


def test_sampler_is_euler_unless_the_switch_or_a_listed_job_says_lcm(monkeypatch, expect_error):
    """LCM only for a listed (weights, job) under an attention it lists; `MINIMAX_H3_SAMPLER` overrides both ways."""
    monkeypatch.setattr(policy, "SAMPLER_LCM_DEFAULT", {"w": {("text", 8): ("dense",)}})
    assert policy.sampler({}, "w", ("text", 8), "dense") == "lcm"
    for weights, job, attention in (
        ("w", ("text", 8), "sol"),
        ("w", ("text", 8), None),
        ("w", ("text", 4), "dense"),
        ("w", ("image", 8), "dense"),
        ("x", ("text", 8), "dense"),
        (None, ("text", 8), "dense"),
    ):
        assert policy.sampler({}, weights, job, attention) == "euler"

    assert policy.sampler({policy.SAMPLER_ENV: "euler"}, "w", ("text", 8), "dense") == "euler"
    assert policy.sampler({policy.SAMPLER_ENV: "lcm"}, None, ("image", 4), None) == "lcm"
    with expect_error(ValueError, "MINIMAX_H3_SAMPLER"):
        policy.sampler({policy.SAMPLER_ENV: "LCM"}, "w", ("text", 8), "dense")


def test_the_lcm_step_runs_on_the_device_by_default_only_for_the_listed_erosmax_job(expect_error):
    """Unset, only ErosMax's 10 s 3 + 2 and 8 + 3 LCM first+last-frame jobs, its 10 s 8 + 3 start-frame and text-only
    jobs, its 5 s 8 + 3 start-frame and text-only jobs, its 6 s 8 + 3 start-frame job and its 15 s 8 + 3
    first+last-frame job, from 2/3 size steps, run on the device. `=0` turns it off
    there too, `=1` on for any job; any other value raises."""
    env = {policy.SAMPLER_ENV: "lcm", policy.LOWRES_SCALE_ENV: "2/3", policy.LOWRES_UPSCALE_ENV: "learned"}
    five, ten, six, fifteen, four, eight = (
        p.video_latent_num_frames(policy.get_num_frames(seconds)) for seconds in (5, 10, 6, 15, 4, 8)
    )
    both, eros, size = ("first", "last"), policy.EROS_MAX_V1_TURBO, (1344, 768)
    for frames, anchors, recipe in (
        (ten, both, (3, 3, 2)),
        (ten, both, (8, 8, 3)),
        (ten, ("first",), (8, 8, 3)),
        (ten, (), (8, 8, 3)),
        (five, ("first",), (8, 8, 3)),
        (five, (), (8, 8, 3)),
        (six, ("first",), (8, 8, 3)),
        (fifteen, both, (8, 8, 3)),
    ):
        assert policy.lcm_device_step(env, eros, anchors, recipe, size, frames)
        off = {**env, policy.LCM_DEVICE_STEP_ENV: "0"}
        assert not policy.lcm_device_step(off, eros, anchors, recipe, size, frames)
    with expect_error(ValueError, "MINIMAX_H3_LCM_DEVICE_STEP is '0' or '1'"):
        policy.lcm_device_step({**env, policy.LCM_DEVICE_STEP_ENV: "true"}, eros, both, (3, 3, 2), size, ten)
    # A reference request names no weights. Mystic, the Euler step, other recipes, 6 s first+last and a start frame alone
    # were not judged; the picker's 10 s 4 + 3 first+last job missed the flicker line and is off.
    for other_env, *other in (
        (env, None, both, (3, 3, 2), size, ten),
        (env, policy.EROS_MAX_V1_TURBO_MYSTIC, both, (3, 3, 2), size, ten),
        ({**env, policy.SAMPLER_ENV: "euler"}, eros, both, (3, 3, 2), size, ten),
        (env, eros, both, (4, 4, 3), size, five),
        (env, eros, both, (4, 4, 3), size, ten),
        (env, eros, both, (8, 8, 3), size, six),
        (env, eros, ("first",), (3, 3, 2), size, ten),
        (env, eros, (), (3, 3, 2), size, ten),
        (env, eros, both, (8, 8, 3), size, five),
        (env, eros, both, (3, 3, 2), size, five),
        (env, eros, (), (8, 8, 3), size, six),
        *((env, eros, ("first",), (8, 8, 3), size, frames) for frames in (four, eight, fifteen)),
    ):
        assert not policy.lcm_device_step(other_env, *other), other
        assert policy.lcm_device_step({**other_env, policy.LCM_DEVICE_STEP_ENV: "1"}, *other), other


def test_refine_steps_is_zero_unless_the_switch_names_a_count(expect_error):
    assert policy.refine_steps({}) == 0
    assert policy.refine_steps({policy.REFINE_STEPS_ENV: "0"}) == 0
    assert policy.refine_steps({policy.REFINE_STEPS_ENV: "3"}) == 3
    for raw in ("", "-1", "3.0", "on"):
        with expect_error(ValueError, "MINIMAX_H3_REFINE_STEPS"):
            policy.refine_steps({policy.REFINE_STEPS_ENV: raw})


def test_refine_denoise_is_the_cards_unless_the_switch_names_one_on_the_quadratic_half(expect_error):
    assert policy.refine_denoise({}) == 0.3
    assert policy.refine_denoise({policy.REFINE_DENOISE_ENV: "0.5"}) == 0.5
    for raw in ("", "0", "0.51", "-0.3", "low", "nan"):
        with expect_error(ValueError, "MINIMAX_H3_REFINE_DENOISE"):
            policy.refine_denoise({policy.REFINE_DENOISE_ENV: raw})


def test_first_latent_hold_is_per_request_and_off_by_default():
    """`MINIMAX_H3_FIRST_LATENT_HOLD=1` adds `first_hold` after a start image, within the arena."""
    on = {policy.FIRST_LATENT_HOLD_ENV: "1"}
    assert policy.image_keyframe_anchors(True, False, {}) == ("first",)
    assert policy.image_keyframe_anchors(True, False, {policy.FIRST_LATENT_HOLD_ENV: "0"}) == ("first",)
    assert policy.image_keyframe_anchors(True, False, on, 1008, 2112) == ("first", "first_hold")
    assert policy.image_keyframe_anchors(True, True, on, 704, 2112) == ("first", "first_hold", "last")
    # A first and a last image at 1344x768: three 1008-row blocks overflow the 2112-row cap.
    assert policy.image_keyframe_anchors(True, True, on, 1008, 2112) == ("first", "last")
    assert policy.image_keyframe_anchors(False, True, on, 1008, 2112) == ("last",)
    assert policy.image_keyframe_anchors(False, False, on) == ()


def test_first_hold_keeps_the_image_job_kind():
    """A held start frame is the `image` job kind, so its Sol-Attn, step-cache and sampler defaults stay."""
    assert policy.sol_ref_job_kind(None, ("first", "first_hold")) == "image"
    assert policy.sol_ref_job_kind(None, ("first", "first_hold", "last")) == "last-frame"
    steps = policy.MINIMAX_H3_NUM_INFERENCE_STEPS
    for frames in (38, 72):
        assert policy.step_cache_default(steps, frames, keyframe_anchors=("first", "first_hold")) == (
            policy.step_cache_default(steps, frames, keyframe_anchors=("first",))
        )


def test_hold_first_keyframe_repeats_the_start_block():
    from ....pipelines.minimax_h3.pipeline_minimax_h3 import hold_first_keyframe

    first, last = torch.zeros(4, 3), torch.ones(4, 3)
    assert torch.equal(hold_first_keyframe(first, ("first",)), first)
    assert torch.equal(hold_first_keyframe(first, ("first", "first_hold")), torch.cat([first, first]))
    both = torch.cat([first, last])
    assert torch.equal(hold_first_keyframe(both, ("first", "first_hold", "last")), torch.cat([first, first, last]))


def test_first_hold_keeps_the_seeds_video_and_audio_noise():
    # A held start image draws no extra noise: the same seed gives the same video and audio latents with or without
    # the hold (so a same-seed before/after compares the same clip).
    from ....pipelines.minimax_h3.pipeline_minimax_h3 import draw_request_latents, hold_first_keyframe

    def draw():
        return draw_request_latents(
            torch.Generator().manual_seed(6310),
            condition_latent_shapes=((1, 4, 6),),
            latent_channels=8,
            num_latent_frames=5,
            latent_height=4,
            latent_width=6,
            num_audio_latents=3,
            audio_latent_channels=4,
            patch_size=(1, 2, 2),
        )

    noise, video, audio = draw()
    held, video_h, audio_h = draw()
    held = hold_first_keyframe(held, ("first", "first_hold"))
    assert torch.equal(video, video_h) and torch.equal(audio, audio_h)
    assert torch.equal(held, torch.cat([noise, noise]))


def test_vae_tile_overlap_is_32_only_for_a_listed_first_last_job_unless_the_switch_says(
    monkeypatch, tmp_path, expect_error
):
    """The video decode overlaps its tiles by 32 px only for a listed one-pass first+last-frame job of listed weights
    (ErosMax v1t in 4 forwards at 10 s 1344x768, 10 s 768x1344 and 5 s 1344x768, old Eros in 4 and in 3 forwards at
    10 s 1344x768);
    `H3_VAE_TILE_OVERLAP` overrides both ways. Every job of a pipeline sets the VAE's overlap, so a listed job's 32 px
    never reaches the next job, an adapter pipeline or the reference weights. Warm-up decodes each listed job once at
    32 px, at its own length, and leaves the VAE at its own overlap, also when that decode fails."""
    frames = {seconds: p.video_latent_num_frames(policy.get_num_frames(seconds)) for seconds in (5, 10, 15)}
    both, eros, old = ("first", "last"), policy.EROS_MAX_V1_TURBO, policy.EROS_MAX_BETA7_FIX1
    for seconds, width, height in ((10, 1344, 768), (10, 768, 1344), (5, 1344, 768)):
        assert policy.vae_tile_overlap({}, eros, both, frames[seconds], width, height, 4) == 32
    assert policy.vae_tile_overlap({}, old, both, frames[10], 1344, 768, 4) == 32
    assert policy.vae_tile_overlap({}, old, both, frames[10], 1344, 768, 3) == 32
    assert policy.vae_tile_overlap({}, eros, ("first", "first_hold", "last"), frames[10], 1344, 768, 4) == 32
    for weights, anchors, seconds, width, height, forwards in (
        (eros, (), 10, 1344, 768, 4),
        (eros, ("first",), 10, 1344, 768, 4),
        (eros, both, 15, 1344, 768, 4),  # failed the head row on one seed
        (eros, both, 10, 768, 768, 4),  # decodes the same at both
        (eros, both, 5, 768, 1344, 4),
        (old, both, 10, 768, 1344, 4),
        (old, both, 5, 1344, 768, 4),
        (old, both, 10, 768, 1344, 3),
        (eros, both, 10, 1344, 768, 3),
        (eros, both, 10, 1344, 768, 8),
        (eros, both, 10, 1344, 768, None),  # a low-res stage or a refine pass ran
        (policy.EROS_MAX_V1_TURBO_MYSTIC, both, 10, 1344, 768, 4),
        (None, both, 10, 1344, 768, 4),
    ):
        job = (weights, anchors, frames[seconds], width, height, forwards)
        assert policy.vae_tile_overlap({}, *job) is None, job
        assert policy.vae_tile_overlap({policy.VAE_TILE_OVERLAP_ENV: "32"}, *job) == 32
    assert policy.vae_tile_overlap({policy.VAE_TILE_OVERLAP_ENV: "64"}, eros, both, frames[10], 1344, 768, 4) == 64
    jobs = [(frames[5], 768, 1344), (frames[10], 768, 1344), (frames[10], 1344, 768)]
    assert policy.vae_tile_overlap_32_jobs({}, eros) == jobs
    assert policy.vae_tile_overlap_32_jobs({}, old) == [(frames[10], 768, 1344)]
    assert policy.vae_tile_overlap_32_jobs({}, None) == []
    assert policy.vae_tile_overlap_32_jobs({policy.VAE_TILE_OVERLAP_ENV: "64"}, eros) == []

    class Adapter(MiniMaxH3Pipeline):
        pass

    # A transformer file is known by its header's digest, never by its name.
    listed, other = tmp_path / "renamed.safetensors", tmp_path / "other.safetensors"
    listed.write_bytes((2).to_bytes(8, "little") + b"[]")
    other.write_bytes((2).to_bytes(8, "little") + b"{}")
    monkeypatch.setattr(policy, "VAE_TILE_OVERLAP_32", {hashlib.sha256(b"[]").hexdigest(): ((10, 1344, 768, 4),)})
    monkeypatch.delenv(policy.VAE_TILE_OVERLAP_ENV, raising=False)
    vae = MiniMaxH3Vae.__new__(MiniMaxH3Vae)
    vae.config, vae.tile_size, vae.tile_overlap = MiniMaxH3VaeConfig(), DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP
    vae.decoder = SimpleNamespace(set_matmul_fidelity=lambda fidelity: None)

    def tiling():
        """The tile columns of a 1344x768 decode, and whether its stitch packs the spare mesh columns."""
        return len(vae.decode_tile_grid(48, 84)[1][0]), vae.pack_spare_columns

    released = []  # each trace release, by whose traces

    def pipeline_of(cls=MiniMaxH3Pipeline, task="t2va", file=listed):
        pipeline = cls.__new__(cls)
        pipeline.task, pipeline.transformer_file, pipeline._vae, pipeline.vae_config = task, file, vae, vae.config
        pipeline.mesh_device, pipeline.trace_denoise = SimpleNamespace(get_num_devices=lambda: 32), True
        pipeline._transformer = SimpleNamespace(release_traces=lambda: released.append("denoise"))
        audio = SimpleNamespace(release_trace=lambda: released.append("audio"))
        pipeline._audio_decoder = SimpleNamespace(decoder=audio)
        return pipeline

    def decode(*, references=None, anchors=both, seconds=10, forwards=4, **which):
        pipeline_of(**which)._set_decode_tile_overlap(references, anchors, frames[seconds], 48, 84, forwards)
        return tiling()

    assert decode() == (6, True)
    for job in (
        {"anchors": ("first",)},
        {"seconds": 5},
        {"forwards": 8},
        {"forwards": None},
        {"file": other},
        {"file": None},
        {"cls": Adapter},
        {"task": "ref2va"},
        {"references": ["image"]},
    ):
        assert decode() == (6, True)
        assert decode(**job) == (7, False), job

    warmed = []  # each warm-up decode: its latent's frames and size, and the tiling it ran at
    vae.decode = lambda latents, output_type: warmed.append((tuple(latents.shape[2:]), tiling(), output_type))
    for which, jobs in (({}, 1), ({"file": other}, 0), ({"cls": Adapter}, 0), ({"task": "ref2va"}, 0)):
        warmed.clear()
        pipeline_of(**which)._warm_vae_decode_overlap_32()
        # the listed job's whole length: one chunk misses the stitch programs of its packed waves
        assert warmed == [((frames[10], 48, 84), (6, True), "yuv420")] * jobs, which
        assert tiling() == (7, False)

    # A listed job's first decode on a pipeline builds its programs, under no trace: the denoise traces are released
    # ahead of it, once (with `MINIMAX_H3_RECAPTURE_KEEPS_AUDIO=0` the audio decoder's too). The load's warm-up has
    # built them already, a decode at the VAE's own overlap builds nothing new, and a pipeline that traces no denoise
    # (a 4x8 mesh) has no trace to release.
    for traced, warm_up, keeps_audio, expected in (
        (True, False, "1", ["denoise"]),
        (True, False, "0", ["audio", "denoise"]),
        (True, True, "1", []),
        (False, False, "0", []),
    ):
        monkeypatch.setenv("MINIMAX_H3_RECAPTURE_KEEPS_AUDIO", keeps_audio)
        pipeline = pipeline_of()
        pipeline.trace_denoise = traced
        if warm_up:
            pipeline._warm_vae_decode_overlap_32()
        released.clear()
        pipeline._set_decode_tile_overlap(None, both, frames[10], 48, 84, 8)
        assert released == []
        pipeline._set_decode_tile_overlap(None, both, frames[10], 48, 84, 4)
        pipeline._set_decode_tile_overlap(None, both, frames[10], 48, 84, 4)
        assert released == expected, (traced, warm_up, keeps_audio)
        assert tiling() == (6, True)
    monkeypatch.delenv("MINIMAX_H3_RECAPTURE_KEEPS_AUDIO")

    def failing(latents, output_type):
        raise RuntimeError("no room")

    vae.decode = failing
    with expect_error(RuntimeError, "no room"):
        pipeline_of()._warm_vae_decode_overlap_32()
    assert tiling() == (7, False)  # a failed warm decode leaves the VAE at its own overlap
    vae.decode = lambda latents, output_type: warmed.append((tuple(latents.shape[2:]), tiling(), output_type))
    warmed.clear()

    released.clear()
    monkeypatch.setenv(policy.VAE_TILE_OVERLAP_ENV, "64")
    assert decode() == (7, True)
    pipeline_of()._warm_vae_decode_overlap_32()  # the switch gives every decode its overlap: no cell to warm
    assert warmed == []
    monkeypatch.setenv(policy.VAE_TILE_OVERLAP_ENV, "32")
    assert decode(anchors=()) == (6, True)
    assert released == []  # nor a first decode to release for: the load's warm-up ran at the switch's overlap


def test_chroma_ramp_trim_is_only_for_the_listed_two_pass_start_picture_job():
    """A decoded clip is held at the colour of its own first frame only for the two-pass start-picture jobs listed
    for ErosMax v1t: 8 forwards at two thirds of the size, the learned upscaler, 3 refine forwards.
    `MINIMAX_H3_CHROMA_RAMP_TRIM=0` turns it off. Every other job, recipe and file decodes as before."""
    frames = {seconds: p.video_latent_num_frames(policy.get_num_frames(seconds)) for seconds in range(4, 16)}
    learned = {policy.LOWRES_UPSCALE_ENV: "learned"}
    off = {**learned, policy.CHROMA_RAMP_TRIM_ENV: "0"}
    eros, passes = policy.EROS_MAX_V1_TURBO, (8, 896, 512, 3)
    for width, height, low_width, low_height, lengths in (
        (1344, 768, 896, 512, (10, 5, 4, 6, 8, 15)),
        (768, 768, 512, 512, (4, 8, 10, 15)),
    ):
        for seconds in lengths:
            job = (learned, eros, "image", frames[seconds], width, height, (8, low_width, low_height, 3))
            assert policy.chroma_ramp_trim(*job), job
    for env, weights, kind, seconds, width, height, ran in (
        (off, eros, "image", 10, 1344, 768, passes),
        ({}, eros, "image", 10, 1344, 768, passes),  # not through the learned upscaler
        (learned, policy.EROS_MAX_V1_TURBO_MYSTIC, "image", 10, 1344, 768, passes),
        (learned, eros, "text", 10, 1344, 768, passes),
        (learned, eros, "image", 7, 1344, 768, passes),
        (learned, eros, "image", 10, 1344, 768, None),  # one pass, or one of the two alone
    ):
        job = (env, weights, kind, frames[seconds], width, height, ran)
        assert not policy.chroma_ramp_trim(*job), job


def test_the_text_only_key_leaves_a_reference_jobs_anchored_pictures_out_of_its_prompt(expect_error):
    voice = rp.MiniMaxH3PreparedReference(kind="audio", has_audio=True)
    own = rp.MiniMaxH3PreparedReference(kind="image")
    first, last = (rp.MiniMaxH3PreparedReference(kind="image", anchor=anchor) for anchor in ("first", "last"))
    prepared = [voice, own, first, last]
    assert policy.prompt_references({policy.PROMPT_KEYFRAMES_ENV: "0"}, prepared) == [voice, own]
    assert policy.prompt_references({policy.PROMPT_KEYFRAMES_ENV: "1"}, prepared) == prepared
    assert policy.prompt_references({}, prepared) == prepared
    with expect_error(ValueError, policy.PROMPT_KEYFRAMES_ENV):
        policy.prompt_references({policy.PROMPT_KEYFRAMES_ENV: "no"}, prepared)

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only parity gate for the MiniMax-H3 packed sequence: checkpoint contracts, exact
assertions (drift is silent). Golden digests come from a run verified bit-exact against the
minimax-h3 diffusers branch; when that branch is installed the layout is re-checked directly."""

import hashlib

import numpy as np
import pytest
import torch

from ....pipelines.minimax_h3 import packing as p
from ....pipelines.minimax_h3 import packing_ref2va as rp
from ....pipelines.minimax_h3 import policy
from ....pipelines.minimax_h3 import references as R

# (label, latent_height, latent_width, num_frames, keyframe_anchors)
BRINGUP = ("bringup", 544 // 16, 960 // 16, 124, ("first", "last"))
CANONICAL = ("canonical", 768 // 16, 1344 // 16, 192, ("first",))
T2VA = ("t2va_768p_5s", 768 // 16, 1344 // 16, 124, ())

# sequence_length, latent frames, audio latents, sha256[:16] of position_ids and token_tags
GOLDEN = {
    "bringup": (21301, 37, 207, "dcd77044930c7e5f", "320f230cf65b8e0b"),
    "canonical": (60101, 57, 320, "3d2878587ddfdc7d", "bc71672198e60490"),
}

# One 1024x1024 reference picture, 6 s 1344x768: sequence_length and the two digests of today's ref2va layout
REF2VA_PLAIN = (49860, "0fbd9780b1f54371", "b1e727a2afd24f59")

TEXT_LEN = 997
VISION_BLOCK = slice(20, 70)  # a keyframe's vision block: text rows tagged video


def _text_tags():
    tags = torch.ones(TEXT_LEN, dtype=torch.long)
    tags[VISION_BLOCK] = p.MINIMAX_H3_VIDEO_TAG
    return tags


def _layout(latent_height, latent_width, num_frames, anchors):
    return p.build_packed_sequence(
        _text_tags(),
        p.video_latent_num_frames(num_frames),
        latent_height,
        latent_width,
        p.audio_latent_num_frames(num_frames),
        (1, 2, 2),
        anchors,
    )


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()[:16]


@pytest.mark.parametrize("num_frames,latents", [(5, 2), (22, 7), (39, 12), (124, 37), (192, 57), (362, 107)])
def test_video_latent_num_frames(num_frames, latents):
    assert p.video_latent_num_frames(num_frames) == latents


def test_video_latent_num_frames_rejects_unaligned(expect_error):
    with expect_error(ValueError, "17n \\+ 5"):
        p.video_latent_num_frames(120)


@pytest.mark.parametrize("num_frames,latents", [(124, 207), (192, 320), (362, 603)])
def test_audio_latent_num_frames(num_frames, latents):
    assert p.audio_latent_num_frames(num_frames) == latents


@pytest.mark.parametrize(
    "aspect,canvas",
    [
        ((16, 9), (768, 1344)),
        ((9, 16), (1344, 768)),
        ((1, 1), (768, 768)),
        ((4, 3), (768, 1024)),
    ],
)
def test_resolve_canvas_size(aspect, canvas):
    assert p.resolve_canvas_size(*aspect) == canvas
    assert canvas[0] % p.MINIMAX_H3_CANVAS_MULTIPLE == 0
    assert canvas[1] % p.MINIMAX_H3_CANVAS_MULTIPLE == 0


@pytest.mark.parametrize(
    "aspect,message",
    [
        ((5, 1), "aspect ratios from 1:4 to 4:1"),
        ((1, 5), "aspect ratios from 1:4 to 4:1"),
        ((0, 1), "must be positive"),
        ((-16, 9), "must be positive"),
    ],
)
def test_resolve_canvas_size_rejects_out_of_range(aspect, message, expect_error):
    with expect_error(ValueError, message):
        p.resolve_canvas_size(*aspect)


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL], ids=lambda c: c[0])
def test_layout_matches_golden(case):
    label, latent_height, latent_width, num_frames, anchors = case
    sequence_length, latent_frames, audio_latents, position_sha, tag_sha = GOLDEN[label]

    assert p.video_latent_num_frames(num_frames) == latent_frames
    assert p.audio_latent_num_frames(num_frames) == audio_latents

    layout = _layout(latent_height, latent_width, num_frames, anchors)
    assert layout.sequence_length == sequence_length
    assert layout.position_ids.dtype == torch.float64
    assert _digest(layout.position_ids) == position_sha
    assert _digest(layout.token_tags) == tag_sha


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL], ids=lambda c: c[0])
def test_layout_structure(case):
    _, latent_height, latent_width, num_frames, anchors = case
    layout = _layout(latent_height, latent_width, num_frames, anchors)
    rows_per_frame = (latent_height // 2) * (latent_width // 2)

    assert layout.num_condition_video_rows == len(anchors) * rows_per_frame
    assert layout.num_condition_audio_rows == 0

    covered = torch.cat([layout.text_indices, layout.video_indices, layout.audio_indices]).sort().values
    assert torch.equal(covered, torch.arange(layout.sequence_length))

    assert torch.equal(layout.token_tags[layout.audio_indices[:1]], torch.tensor([p.MINIMAX_H3_AUDIO_TAG]))
    assert (layout.token_tags[layout.video_indices] == p.MINIMAX_H3_VIDEO_TAG).all()
    assert (layout.token_tags[VISION_BLOCK] == p.MINIMAX_H3_VIDEO_TAG).all()
    assert (layout.token_tags[VISION_BLOCK.stop : TEXT_LEN] == p.MINIMAX_H3_TEXT_TAG).all()

    audio_position_ids = layout.position_ids[layout.audio_indices]
    assert (audio_position_ids[:, 1] == 0).all()
    assert audio_position_ids[:, 2].unique().numel() == 2


def test_keyframe_anchor_times():
    """The `last` anchor overshoots the final frame by 5.0 on purpose -- looks like an off-by-one and is not."""
    _, latent_height, latent_width, num_frames, _ = BRINGUP
    latent_frames = p.video_latent_num_frames(num_frames)
    layout = _layout(latent_height, latent_width, num_frames, ("first", "last"))
    rows_per_frame = (latent_height // 2) * (latent_width // 2)

    first_time = layout.position_ids[TEXT_LEN, 0]
    last_time = layout.position_ids[TEXT_LEN + rows_per_frame, 0]
    video_time = layout.position_ids[layout.video_indices[layout.num_condition_video_rows :], 0]

    assert first_time == float(TEXT_LEN)
    assert first_time == video_time.min()
    assert float(last_time) == pytest.approx(
        TEXT_LEN + p._temporal_position_span(latent_frames) - p._ROPE_FRAME_RESCALE
    )
    assert last_time > video_time.max()
    assert float(last_time - video_time.max()) == pytest.approx(5.0)


def _ref2va_layout(*references):
    """The ref2va layout of a 6 s 1344x768 request, with each picture's latent size as its encode gives it."""
    prepared, num_frames = R.prepare_references(list(references), 158, 32000, target_height=768, target_width=1344)
    for reference in prepared:
        reference.latent_width, reference.latent_height = (side // 16 for side in reference.image.size)
    frames, audio = p.video_latent_num_frames(num_frames), p.audio_latent_num_frames(num_frames)
    return prepared, rp.build_ref2va_packed_sequence(_text_tags(), prepared, frames, 48, 84, audio, (1, 2, 2))


def test_ref2va_anchored_pictures_sit_on_the_targets_first_and_last_frame():
    """An anchored reference picture is placed as an fl2va keyframe; a request without one packs as before."""
    picture = lambda width, height: np.full((height, width, 3), 128, dtype=np.uint8)
    sheet = rp.MiniMaxH3Reference(image=picture(1024, 1024))
    start = rp.MiniMaxH3Reference(image=picture(1920, 1080), anchor="first")
    last = rp.MiniMaxH3Reference(image=picture(1344, 768), anchor="last")

    job_kind = lambda prepared: policy.sol_ref_job_kind([reference.job_kind for reference in prepared], ())
    prepared, plain = _ref2va_layout(sheet)
    assert (plain.sequence_length, _digest(plain.position_ids), _digest(plain.token_tags)) == REF2VA_PLAIN
    assert job_kind(prepared) == "reference"

    # Anchored pictures are packed after the caller's own, on the target's canvas. The job is a kind of its own:
    # it has no Sol-Attn default entry, as the plain reference job has.
    prepared, layout = _ref2va_layout(start, sheet, last)
    assert [reference.anchor for reference in prepared] == [None, "first", "last"]
    assert [reference.image.size for reference in prepared[1:]] == [(1344, 768)] * 2
    assert job_kind(prepared) == "media-reference"

    rows = 24 * 42
    sheet_end = TEXT_LEN + prepared[0].num_video_rows
    first_rows = layout.position_ids[sheet_end : sheet_end + rows]
    last_rows = layout.position_ids[sheet_end + rows : sheet_end + 2 * rows]
    video = layout.position_ids[layout.video_indices[layout.num_condition_video_rows :]]
    origin = float(TEXT_LEN + 1)  # the sheet's one slot; the anchored pictures take none

    assert layout.num_condition_video_rows == prepared[0].num_video_rows + 2 * rows
    assert torch.equal(layout.position_ids[:sheet_end], plain.position_ids[:sheet_end])
    assert torch.equal(layout.position_ids[sheet_end + 2 * rows :], plain.position_ids[sheet_end:])
    assert torch.equal(first_rows, video[:rows])
    assert torch.equal(last_rows[:, 1:], video[:rows, 1:])
    assert (first_rows[:, 0] == origin).all()
    last_time = origin + p._temporal_position_span(p.video_latent_num_frames(158)) - p._ROPE_FRAME_RESCALE
    assert (last_rows[:, 0] == last_time).all()
    fl2va = _layout(48, 84, 158, ("first", "last")).position_ids[TEXT_LEN : TEXT_LEN + 2 * rows]
    assert torch.equal(fl2va[:, 1:], torch.cat([first_rows, last_rows])[:, 1:])
    assert torch.allclose(fl2va[:, 0] + 1.0, torch.cat([first_rows, last_rows])[:, 0], rtol=0, atol=1e-9)


def test_ref2va_anchor_is_first_or_last_on_an_image(expect_error):
    picture = np.zeros((64, 64, 3), dtype=np.uint8)
    with expect_error(ValueError, "anchor must be"):
        rp.MiniMaxH3Reference(image=picture, anchor="middle")
    with expect_error(ValueError, "anchor must be"):
        rp.MiniMaxH3Reference(video=np.zeros((22, 64, 64, 3), dtype=np.uint8), anchor="first")


def test_ref2va_anchored_picture_is_refused_before_the_encode(expect_error):
    """One picture per anchor, within 1:4 and 4:1, on a request that names its target size."""
    anchored = lambda width, height: rp.MiniMaxH3Reference(image=np.zeros((height, width, 3), np.uint8), anchor="last")
    with expect_error(ValueError, "one reference picture per anchor"):
        _ref2va_layout(anchored(64, 64), anchored(64, 64))
    with expect_error(ValueError, "must be within 1:4 and 4:1"):
        _ref2va_layout(anchored(16, 80))
    with expect_error(ValueError, "needs the target size"):
        R.prepare_references([anchored(64, 64)], 158, 32000)


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL, T2VA], ids=lambda c: c[0])
def test_slot_routing_pins_condition_rows(case):
    """Condition rows stay on their own slot; generated video/text share the video slot; audio is separate."""
    _, latent_height, latent_width, num_frames, anchors = case
    layout = _layout(latent_height, latent_width, num_frames, anchors)
    row_slot, roles = p.build_slot_routing(layout)

    expected = ("video", "audio", "condition_video") if anchors else ("video", "audio")
    assert roles == expected

    video_t, audio_t, cond_t = 0.7, 0.5, p.MINIMAX_H3_KEYFRAME_NOISE_AUG
    kwargs = dict(video_timestep=video_t, audio_timestep=audio_t)
    if "condition_video" in roles:
        kwargs["condition_video_timestep"] = cond_t
    levels = p.slot_levels(roles, **kwargs)
    resolved = levels[row_slot]

    condition_rows = layout.video_indices[: layout.num_condition_video_rows]
    target_rows = layout.video_indices[layout.num_condition_video_rows :]
    if condition_rows.numel():
        assert (resolved[condition_rows] == cond_t).all()
    assert (resolved[target_rows] == video_t).all()
    assert (resolved[layout.audio_indices] == audio_t).all()
    assert (resolved[layout.text_indices] == video_t).all()

    kwargs["video_timestep"] = kwargs["audio_timestep"] = 0.0
    merged = p.slot_levels(roles, **kwargs)
    assert merged.shape == (len(roles),)
    assert merged[roles.index("video")].item() == merged[roles.index("audio")].item() == 0.0


def test_slot_levels_requires_present_roles(expect_error):
    with expect_error(ValueError, "missing values for roles"):
        p.slot_levels(("video", "audio", "condition_video"), video_timestep=0.1, audio_timestep=0.2)


def test_slot_routing_pins_roles_across_presence():
    """Pinned roles fix the slot set regardless of which roles have rows."""
    _, latent_height, latent_width, num_frames, _ = T2VA
    layout = _layout(latent_height, latent_width, num_frames, ())
    pinned = ("video", "audio", "condition_video")

    row_slot, roles = p.build_slot_routing(layout, roles=pinned)
    assert roles == pinned
    assert row_slot.max().item() < len(pinned)
    assert (row_slot != 2).all()


def test_slot_routing_rejects_a_role_it_would_drop(expect_error):
    """A layout with rows for a role outside the pinned set is an error, not a silent mis-slot."""
    _, latent_height, latent_width, num_frames, _ = CANONICAL
    layout = _layout(latent_height, latent_width, num_frames, ("first",))
    with expect_error(ValueError, "rows for roles"):
        p.build_slot_routing(layout, roles=("video", "audio"))


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL, T2VA], ids=lambda c: c[0])
def test_adaln_indices_are_unsigned_table_rows(case):
    """The pipeline uploads the slot and adaLN rows as uint32 with no device typecast: all >= 0, inside the table."""
    _, latent_height, latent_width, num_frames, anchors = case
    layout = _layout(latent_height, latent_width, num_frames, anchors)
    row_slot, roles = p.build_slot_routing(layout)
    rows = p.adaln_indices(layout.token_tags, row_slot)
    assert row_slot.min().item() >= 0
    assert rows.min().item() >= 0
    assert rows.max().item() < len(roles) * p.MINIMAX_H3_MODALITY_NUM
    # the reference tags padding rows -1; the clamp keeps them on the slot's first row
    padded = p.adaln_indices(torch.full((4,), -1, dtype=torch.long), row_slot[:4])
    assert torch.equal(padded, row_slot[:4] * p.MINIMAX_H3_MODALITY_NUM)


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL], ids=lambda c: c[0])
def test_patchify_round_trip(case):
    _, latent_height, latent_width, num_frames, _ = case
    latent_frames = p.video_latent_num_frames(num_frames)
    latents = torch.randn(1, 24, latent_frames, latent_height, latent_width)

    rows = p.patchify_video_latents(latents, (1, 2, 2))
    assert rows.shape == (latent_frames * (latent_height // 2) * (latent_width // 2), 24 * 4)
    restored = p.unpatchify_video_tokens(rows, latent_frames, latent_height, latent_width, 24, (1, 2, 2))
    assert torch.equal(restored, latents)


def test_unpack_audio_tokens_is_channel_major():
    num_audio_latents, channels = 207, p.MINIMAX_H3_AUDIO_CHANNELS
    rows = torch.randn(num_audio_latents * channels, 32)
    unpacked = p.unpack_audio_tokens(rows, num_audio_latents)

    assert unpacked.shape == (channels, 32, num_audio_latents)
    assert torch.equal(unpacked[0], rows[:num_audio_latents].transpose(0, 1))
    assert torch.equal(unpacked[1], rows[num_audio_latents:].transpose(0, 1))


ROPE_FREQ_DIM = 16
ROPE_THETA = 10000.0


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL, T2VA], ids=lambda c: c[0])
def test_rope_tables_match_reference(case):
    """torch.equal, not PCC: merely-close is the regression."""
    rope_module = pytest.importorskip(
        "diffusers.models.transformers.transformer_minimax_h3",
        reason="requires the minimax-h3 diffusers branch",
    )
    _, latent_height, latent_width, num_frames, anchors = case
    layout = _layout(latent_height, latent_width, num_frames, anchors)

    reference = rope_module.MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)
    with torch.no_grad():
        want_cos, want_sin = reference(layout.position_ids)
    got_cos, got_sin = p.build_rope_tables(layout.position_ids, rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)

    assert torch.equal(got_cos, want_cos), "rope cos is not bit-exact against the reference"
    assert torch.equal(got_sin, want_sin), "rope sin is not bit-exact against the reference"


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL, T2VA], ids=lambda c: c[0])
def test_rope_tables_shape_and_dtype(case):
    _, latent_height, latent_width, num_frames, anchors = case
    layout = _layout(latent_height, latent_width, num_frames, anchors)
    cos, sin = p.build_rope_tables(layout.position_ids, rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)

    assert cos.shape == sin.shape == (layout.sequence_length, 2 * 3 * ROPE_FREQ_DIM)
    assert cos.shape[-1] == 96 < 128, "rotary width must stay narrower than head_dim"
    assert cos.dtype == sin.dtype == torch.float32
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    half = cos.shape[-1] // 2
    assert torch.equal(cos[:, :half], cos[:, half:])
    assert torch.equal(sin[:, :half], sin[:, half:])


def test_rope_tables_distinguish_the_three_axes():
    """A collapse to 1-D rope would look like weak spatial coherence."""
    _, latent_height, latent_width, num_frames, anchors = T2VA
    layout = _layout(latent_height, latent_width, num_frames, anchors)
    cos, _ = p.build_rope_tables(layout.position_ids, rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)

    row = int(layout.video_indices[-1])
    t_block, h_block, w_block = (
        cos[row, :ROPE_FREQ_DIM],
        cos[row, ROPE_FREQ_DIM : 2 * ROPE_FREQ_DIM],
        cos[row, 2 * ROPE_FREQ_DIM : 3 * ROPE_FREQ_DIM],
    )
    assert not torch.equal(t_block, h_block)
    assert not torch.equal(h_block, w_block)


@pytest.mark.parametrize("case", [BRINGUP, CANONICAL], ids=lambda c: c[0])
def test_matches_diffusers_reference(case):
    reference = pytest.importorskip(
        "diffusers.modular_pipelines.minimax_h3.packing",
        reason="requires the minimax-h3 diffusers branch",
    )
    _, latent_height, latent_width, num_frames, anchors = case
    kwargs = dict(
        text_token_tags=_text_tags(),
        num_latent_frames=p.video_latent_num_frames(num_frames),
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=p.audio_latent_num_frames(num_frames),
        patch_size=(1, 2, 2),
        keyframe_anchors=anchors,
    )
    ours = p.build_packed_sequence(**kwargs)
    theirs = reference.build_packed_sequence(**kwargs)

    assert ours.sequence_length == theirs.sequence_length
    assert torch.equal(ours.position_ids, theirs.position_ids)
    assert torch.equal(ours.token_tags, theirs.token_tags)
    assert torch.equal(ours.video_indices, theirs.video_indices)
    assert torch.equal(ours.audio_indices, theirs.audio_indices)
    assert ours.num_condition_video_rows == theirs.num_condition_video_rows


def test_first_hold_anchor_sits_at_latent_one():
    """`first_hold` repeats the start image's block at latent frame 1's rotary time."""
    _, latent_height, latent_width, num_frames, _ = CANONICAL
    layout = _layout(latent_height, latent_width, num_frames, ("first", "first_hold"))
    rows = layout.num_condition_video_rows // 2
    start = _text_tags().shape[0]
    video_start = layout.sequence_length - p.video_latent_num_frames(num_frames) * rows
    first = layout.position_ids[start : start + rows]
    hold = layout.position_ids[start + rows : start + 2 * rows]
    assert torch.equal(first, layout.position_ids[video_start : video_start + rows])
    assert torch.equal(hold, layout.position_ids[video_start + rows : video_start + 2 * rows])

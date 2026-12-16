# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of a request's prompt-encode and keyframe-encode reuse: the key, what is kept and the off
switches."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm


def _keyframe(red=0, size=(32, 16)):
    return Image.new("RGB", size, (red, 0, 0))


def _fake_pipeline(monkeypatch):
    fake = SimpleNamespace(_prompt_reuse={}, mesh_device="mesh", encoded=[], read_back=[], _log=lambda message: None)

    def encode_prompt(prompt, *, keyframes=(), references=()):
        fake.encoded.append(prompt)
        return ("device", prompt), torch.full((3,), len(fake.encoded))

    fake.encode_prompt = encode_prompt
    monkeypatch.setattr(
        pm, "local_device_to_torch", lambda embeds: fake.read_back.append(embeds[1]) or ("host", embeds[1])
    )
    monkeypatch.setattr(pm, "bf16_tensor", lambda host, device: ("uploaded", host[1], device))
    return fake


def _encode(fake, prompt, keyframes=(), flavor="fl2va"):
    return pm.MiniMaxH3Pipeline._encode_request_prompt(fake, flavor, prompt, keyframes)[0]


@pytest.mark.parametrize(
    "other",
    [
        ("t2va", "a cat", [_keyframe(), _keyframe(1)]),
        ("fl2va", "a dog", [_keyframe(), _keyframe(1)]),
        ("fl2va", "a cat", [_keyframe(), _keyframe(2)]),
        ("fl2va", "a cat", [_keyframe(1), _keyframe()]),
        ("fl2va", "a cat", [_keyframe(), _keyframe(1, size=(16, 32))]),
        ("fl2va", "a cat", [_keyframe()]),
    ],
    ids=["task", "prompt", "pixels", "order", "size", "count"],
)
def test_the_key_tells_apart_what_the_encode_depends_on(other):
    same = ("fl2va", "a cat", [_keyframe(), _keyframe(1)])
    assert pm.prompt_reuse_key(*same) == pm.prompt_reuse_key("fl2va", "a cat", [_keyframe(), _keyframe(1)])
    assert pm.prompt_reuse_key(*same) != pm.prompt_reuse_key(*other)


def test_a_request_keeps_its_encode_once_it_repeats_and_uploads_it_from_then_on(monkeypatch):
    monkeypatch.delenv(pm._PROMPT_REUSE_ENV, raising=False)
    fake = _fake_pipeline(monkeypatch)
    assert _encode(fake, "a cat", [_keyframe()]) == ("device", "a cat")
    # A request that never repeats pays no readback.
    assert fake.read_back == []
    assert _encode(fake, "a cat", [_keyframe()]) == ("device", "a cat")
    assert fake.read_back == ["a cat"]
    assert (
        _encode(fake, "a cat", [_keyframe()]) == _encode(fake, "a cat", [_keyframe()]) == ("uploaded", "a cat", "mesh")
    )
    # A reuse hands back the tags of the encode it kept, the second one.
    assert pm.MiniMaxH3Pipeline._encode_request_prompt(fake, "fl2va", "a cat", [_keyframe()])[1].tolist() == [2, 2, 2]
    assert _encode(fake, "a cat", [_keyframe(1)]) == ("device", "a cat")
    assert fake.encoded == ["a cat", "a cat", "a cat"] and fake.read_back == ["a cat"]


def _reference(kind="image", red=0, has_audio=False, num_frames=24):
    if kind == "image":
        return pm.MiniMaxH3PreparedReference(kind=kind, image=_keyframe(red))
    frames = np.full((num_frames, 16, 32, 3), red, np.uint8) if kind == "video" else None
    return pm.MiniMaxH3PreparedReference(kind=kind, has_audio=has_audio, frames=frames)


def test_a_reference_request_reuses_its_encode_until_its_prompt_or_a_reference_changes(monkeypatch):
    monkeypatch.delenv(pm._PROMPT_REUSE_ENV, raising=False)
    fake = _fake_pipeline(monkeypatch)

    def encode(prompt, references):
        return pm.MiniMaxH3Pipeline._encode_request_prompt(fake, "ref2va", prompt, [], references)[0]

    picture, video, sound = _reference(), _reference("video"), _reference("audio", has_audio=True)
    same = [picture, video, sound]
    assert encode("a cat", same) == encode("a cat", same) == ("device", "a cat")
    assert encode("a cat", same) == encode("a cat", same) == ("uploaded", "a cat", "mesh")
    changed = {
        "prompt": ("a dog", same),
        "picture pixels": ("a cat", [_reference(red=1), video, sound]),
        "video pixels": ("a cat", [picture, _reference("video", red=1), sound]),
        "video length": ("a cat", [picture, _reference("video", num_frames=36), sound]),
        "soundtrack label": ("a cat", [picture, _reference("video", has_audio=True), sound]),
        "order": ("a cat", [video, picture, sound]),
        "count": ("a cat", [picture, video]),
    }
    for what, (prompt, references) in changed.items():
        assert encode(prompt, references) == ("device", prompt), what
    assert len(fake.encoded) == 2 + len(changed) and fake.read_back == ["a cat"]


def test_the_oldest_of_five_requests_is_forgotten(monkeypatch):
    monkeypatch.delenv(pm._PROMPT_REUSE_ENV, raising=False)
    fake = _fake_pipeline(monkeypatch)
    for prompt in ("1", "1", "2", "2", "3", "4"):
        _encode(fake, prompt)
    # A reuse makes "1" the most recent, so the fifth prompt drops "2" and its kept encode.
    assert _encode(fake, "1") == ("uploaded", "1", "mesh")
    _encode(fake, "5")
    assert len(fake._prompt_reuse) == pm._PROMPT_REUSE_KEPT
    assert _encode(fake, "1") == ("uploaded", "1", "mesh")
    assert _encode(fake, "2") == ("device", "2")
    assert fake.encoded == ["1", "1", "2", "2", "3", "4", "5", "2"] and fake.read_back == ["1", "2"]


def test_the_off_switch_encodes_every_request(monkeypatch):
    monkeypatch.setenv(pm._PROMPT_REUSE_ENV, "0")
    fake = _fake_pipeline(monkeypatch)
    assert _encode(fake, "a cat") == _encode(fake, "a cat") == ("device", "a cat")
    assert fake.encoded == ["a cat", "a cat"] and not fake._prompt_reuse


def _fake_keyframe_pipeline():
    fake = SimpleNamespace(_keyframe_reuse={}, _vae="vae", encoded=[], _log=lambda message: None)

    def encode_keyframes(vae, keyframes):
        fake.encoded.append([k.getpixel((0, 0))[0] for k in keyframes])
        return torch.full((len(keyframes), 2), float(len(fake.encoded)))

    fake._encode_keyframes = encode_keyframes
    return fake


def _rows(fake, *reds, size=(32, 16)):
    pictures = pm.request_pictures([_keyframe(red, size) for red in reds], None)
    return pm.MiniMaxH3Pipeline._encode_request_keyframes(fake, *pictures)


def test_a_repeated_set_of_keyframes_runs_one_encode(monkeypatch):
    monkeypatch.delenv(pm._KEYFRAME_REUSE_ENV, raising=False)
    fake = _fake_keyframe_pipeline()
    first = _rows(fake, 1, 2)
    assert _rows(fake, 1, 2) is first and fake.encoded == [[1, 2]]
    # Another order, picture, size or count is another set: one device pass encodes a whole set.
    for reds, size in (((2, 1), (32, 16)), ((1, 3), (32, 16)), ((1, 2), (16, 32)), ((1,), (32, 16))):
        assert _rows(fake, *reds, size=size) is not first
    assert len(fake.encoded) == 5


def test_keyframe_rows_are_kept_for_the_last_few_sets(monkeypatch):
    monkeypatch.delenv(pm._KEYFRAME_REUSE_ENV, raising=False)
    fake = _fake_keyframe_pipeline()
    for red in (1, 2, 1, 3, 4, 5, 1, 2):  # 1 is used again before the fifth set arrives: 2 is the one dropped
        _rows(fake, red)
    assert fake.encoded == [[1], [2], [3], [4], [5], [2]]
    assert len(fake._keyframe_reuse) == pm._KEYFRAME_REUSE_KEPT


def test_the_keyframe_off_switch_encodes_every_request(monkeypatch):
    monkeypatch.setenv(pm._KEYFRAME_REUSE_ENV, "0")
    fake = _fake_keyframe_pipeline()
    first, second = _rows(fake, 1), _rows(fake, 1)
    assert first is not second and fake.encoded == [[1], [1]] and not fake._keyframe_reuse


@pytest.mark.parametrize("text_len", [40, 333])
def test_a_new_prompt_length_builds_its_rotary_tables_from_the_distinct_coordinates(monkeypatch, text_len):
    """A clip with a new prompt length builds its rotary tables between two forwards. The trig runs once per
    distinct coordinate of an axis, not once per row, and the tables are the per-row ones bit for bit."""
    head_dim, padded_len = 128, 36864
    layout = pm.build_packed_sequence(torch.ones(text_len, dtype=torch.long), 31, 48, 84, 126, (1, 2, 2), ())
    position_ids = torch.cat(
        [layout.position_ids, layout.position_ids.new_zeros(padded_len - len(layout.position_ids), 3)]
    )
    want = pm.prepare_rope_tables(*pm.build_rope_tables(position_ids, rope_freq_dim=16, rope_theta=10000.0), head_dim)

    build, trig_rows = pm.build_rope_tables, []

    def counted(position_ids, **kwargs):
        trig_rows.append(len(position_ids))
        return build(position_ids, **kwargs)

    monkeypatch.setattr(pm, "build_rope_tables", counted)
    monkeypatch.setattr(pm, "from_torch", lambda table, **_: table)
    fake = SimpleNamespace(
        rope_freq_dim=16,
        rope_theta=10000.0,
        transformer_config={"attention_head_dim": head_dim},
        mesh_device=None,
        sp_axis=0,
        dynamic_length=False,
    )
    got = pm.MiniMaxH3Pipeline._device_metadata(fake, layout, padded_len)

    assert sum(trig_rows) < padded_len // 10
    for table, reference in zip(got, want):
        assert torch.equal(table.reshape(padded_len, head_dim).view(torch.int32), reference.view(torch.int32))

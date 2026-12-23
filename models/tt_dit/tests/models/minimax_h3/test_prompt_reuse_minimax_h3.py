# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of a request's prompt-encode, vision-output and keyframe-encode reuse: the key, what is kept and
the off switches."""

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


class _FakeTokenizer:
    """One token per character, and the vision marks above them."""

    def convert_tokens_to_ids(self, token):
        return 1000 + ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>").index(token)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(letter) for letter in text]}


def _fake_image_processor(images, return_tensors):
    """16 px patches of the pictures' pixels, one row each."""
    grids = [[1, image.height // 16, image.width // 16] for image in images]
    rows = [torch.from_numpy(np.array(i)).unfold(0, 16, 16).unfold(1, 16, 16).reshape(-1, 768) for i in images]
    return {"pixel_values": torch.cat(rows).float(), "image_grid_thw": torch.tensor(grids)}


_fake_image_processor.merge_size = 2


class _FakeTower:
    """Rows that depend on every patch and on its place in the batch, as the tower's do to the last bit."""

    spatial_merge_size = 2

    def __init__(self):
        self.runs = 0

    def prepare_rope(self, grid_thw):
        return torch.ones(int(grid_thw.prod(-1).sum()), 4), torch.zeros(int(grid_thw.prod(-1).sum()), 4)

    def prepare_pos_embeds(self, grid_thw):
        return torch.zeros(int(grid_thw.prod(-1).sum()), 768)

    def forward(self, patches, *, pos_embeds, rope, cu_seqlens):
        self.runs += 1
        place = torch.arange(1, patches.numel() + 1).reshape(patches.shape)
        merged = (patches * place).reshape(-1, 4 * 768).sum(-1, keepdim=True)
        return merged, [merged + 1, merged + 2, merged + 3]

    def gather_tokens(self, rows):
        return rows


def _vision_pipeline(monkeypatch):
    """The real presentation and `_encode_prompt_device` over a fake tower, and an encoder that returns what it is
    given."""
    monkeypatch.setattr(pm, "bf16_tensor", lambda rows, **placement: rows)
    monkeypatch.setattr(pm, "local_device_to_torch", lambda rows: rows)
    monkeypatch.setattr(pm.ttnn, "to_device", lambda rows, device: rows)
    fake, tower = pm.MiniMaxH3Pipeline.__new__(pm.MiniMaxH3Pipeline), _FakeTower()
    encoder = SimpleNamespace(
        upload_inputs=lambda ids, cos, sin: (ids, (cos, sin)),
        forward=lambda ids, *, pos_embeds, vision_embeds=None, vision_runs=None, deepstack_embeds=(), **_: [
            [ids, *pos_embeds, torch.tensor(vision_runs or []), *(() if vision_embeds is None else (vision_embeds,))]
            + list(deepstack_embeds)
        ],
    )
    rope = {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_theta": 10000.0}
    fake.__dict__.update(
        task="ref2va",
        sp_factor=1,
        sp_axis=0,
        mesh_device=None,
        vision_patch_ladder=None,
        _tokenizer=_FakeTokenizer(),
        _image_processor=_fake_image_processor,
        _text_config={"rope_scaling": rope, "head_dim": 8, "rope_theta": 10000.0},
        _vision_config={"spatial_merge_size": 2},
        _force_vision_pad=None,
        _warm_encoder_layers=None,
        _vision_reuse={},
        _log=lambda message: None,
        _prepare_text_encoder=lambda: encoder,
        _prepare_vision_tower=lambda: tower,
    )
    return fake, tower


def _answers(monkeypatch, on, requests, task="ref2va"):
    """Each request's encode, a new text every time, and how often the vision tower ran."""
    monkeypatch.setenv(pm._VISION_REUSE_ENV, "1" if on else "0")
    fake, tower = _vision_pipeline(monkeypatch)
    out = []
    for number, pictures in enumerate(requests):
        if task == "ref2va":
            pictures = [pm.MiniMaxH3PreparedReference(kind="image", image=picture) for picture in pictures]
            pictures = [pm.MiniMaxH3PreparedReference(kind="audio", has_audio=True), *pictures]
        named = {"references" if task == "ref2va" else "keyframes": pictures}
        embeds, tags = fake._encode_prompt_device(f"answer {number}", **named)
        out.append([*embeds, tags])
    return out, tower.runs


def _picture(seed, size=(64, 32)):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), np.uint8))


A, B, C, D = 1, 2, 3, 4


@pytest.mark.parametrize("task", ["ref2va", "fl2va"])
@pytest.mark.parametrize(
    "requests, tower_runs",
    [
        ([(A, B)] * 5, 2),
        ([(A, B)] * 3 + [(C, B)] * 3, 4),
        ([(A, B)] * 3 + [(A, C)] * 3, 4),
        ([(A, B)] * 3 + [(C, D)] * 3, 4),
        ([(A, B)] * 3 + [(B, A)] * 3 + [(A, B)], 4),
        ([(A, B), (C, D)] * 4, 4),
        ([(A,)] * 3 + [(A, B)] * 3 + [(B,)], 5),
        ([()] * 3, 0),
    ],
    ids=["same", "start_changed", "last_changed", "both_changed", "swapped", "two_streams", "count", "no_picture"],
)
def test_a_kept_vision_output_gives_the_encode_of_a_new_one(monkeypatch, task, requests, tower_runs):
    requests = [[_picture(seed) for seed in pictures] for pictures in requests]
    want, every = _answers(monkeypatch, False, requests, task)
    got, runs = _answers(monkeypatch, True, requests, task)
    assert every == sum(map(bool, requests)) and runs == tower_runs
    for number, (a, b) in enumerate(zip(want, got)):
        assert len(a) == len(b) and all(map(torch.equal, a, b)), f"request {number}"


def test_a_file_name_with_new_content_is_a_new_picture(monkeypatch, tmp_path):
    def opened(seed):
        _picture(seed).save(tmp_path / "start.png")
        return [Image.open(tmp_path / "start.png").convert("RGB")]

    # The fifth has the first one's bytes in another shape.
    requests = (
        [opened(A) for _ in range(3)]
        + [opened(B)]
        + [[Image.frombytes("RGB", (32, 64), _picture(A).tobytes())]]
        + [opened(A)]
    )
    want, _ = _answers(monkeypatch, False, requests)
    got, runs = _answers(monkeypatch, True, requests)
    assert runs == 4 and all(torch.equal(x, y) for a, b in zip(want, got) for x, y in zip(a, b))


def test_only_the_last_few_picture_sets_are_kept_and_a_video_never(monkeypatch):
    monkeypatch.setenv(pm._VISION_REUSE_ENV, "1")
    fake, tower = _vision_pipeline(monkeypatch)
    for seed in (1, 1, 2, 3, 4, 1, 5, 1, 2):  # 1 is used again before the fifth set arrives: 2 is the one dropped
        fake._encode_prompt_device("a cat", keyframes=[_picture(seed)])
    assert tower.runs == 7 and len(fake._vision_reuse) == pm._VISION_REUSE_KEPT
    assert [kept is not None for kept in fake._vision_reuse.values()] == [False, False, True, False]
    assert fake._vision_reuse_key([], [_reference(), _reference("video")]) is None
    assert fake._vision_reuse_key([], [_reference("audio")]) is None
    monkeypatch.delenv(pm._VISION_REUSE_ENV)
    assert fake._vision_reuse_key([_keyframe()], []) is None


def _fake_keyframe_pipeline():
    fake = SimpleNamespace(_keyframe_reuse={}, _vae="vae", encoded=[], _log=lambda message: None)

    def encode_keyframes(vae, keyframes):
        fake.encoded.append([k.getpixel((0, 0))[0] for k in keyframes])
        return torch.full((len(keyframes), 2), float(len(fake.encoded)))

    fake._encode_keyframes = encode_keyframes
    return fake


def _rows(fake, *reds, size=(32, 16)):
    return pm.MiniMaxH3Pipeline._encode_request_keyframes(fake, [_keyframe(red, size) for red in reds])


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

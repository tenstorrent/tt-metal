# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of a request's prompt-encode reuse: its key, the encodes it keeps and its off switch."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm


def _keyframe(red=0, size=(32, 16)):
    return Image.new("RGB", size, (red, 0, 0))


def _fake_pipeline(monkeypatch):
    fake = SimpleNamespace(_prompt_reuse={}, mesh_device="mesh", encoded=[], _log=lambda message: None)

    def encode_prompt(prompt, *, keyframes=()):
        fake.encoded.append(prompt)
        return ("device", prompt), torch.zeros(3)

    fake.encode_prompt = encode_prompt
    monkeypatch.setattr(pm, "local_device_to_torch", lambda embeds: ("host", embeds[1]))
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


def test_a_repeated_request_uploads_the_kept_encode(monkeypatch):
    monkeypatch.delenv(pm._PROMPT_REUSE_ENV, raising=False)
    fake = _fake_pipeline(monkeypatch)
    assert _encode(fake, "a cat", [_keyframe()]) == ("device", "a cat")
    assert _encode(fake, "a cat", [_keyframe()]) == ("uploaded", "a cat", "mesh")
    assert _encode(fake, "a cat", [_keyframe(1)]) == ("device", "a cat")
    assert fake.encoded == ["a cat", "a cat"]


def test_the_oldest_of_five_encodes_is_dropped(monkeypatch):
    monkeypatch.delenv(pm._PROMPT_REUSE_ENV, raising=False)
    fake = _fake_pipeline(monkeypatch)
    for prompt in ("1", "2", "3", "4"):
        _encode(fake, prompt)
    # A reuse makes "1" the most recent, so the fifth prompt drops "2".
    assert _encode(fake, "1") == ("uploaded", "1", "mesh")
    _encode(fake, "5")
    assert len(fake._prompt_reuse) == pm._PROMPT_REUSE_KEPT
    assert _encode(fake, "1") == ("uploaded", "1", "mesh")
    assert _encode(fake, "2") == ("device", "2")
    assert fake.encoded == ["1", "2", "3", "4", "5", "2"]


def test_the_off_switch_encodes_every_request(monkeypatch):
    monkeypatch.setenv(pm._PROMPT_REUSE_ENV, "0")
    fake = _fake_pipeline(monkeypatch)
    assert _encode(fake, "a cat") == _encode(fake, "a cat") == ("device", "a cat")
    assert fake.encoded == ["a cat", "a cat"] and not fake._prompt_reuse

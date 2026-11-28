# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""`encode_prompt` keeps a t2va prompt's encoded rows from its second request and uploads them from its third.

CPU only: the encoder, the device read and the upload are stand-ins that record their calls.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm


def _fake_pipeline(monkeypatch, *, kept):
    calls = SimpleNamespace(encoder=[], read=[], upload=[])
    managers = SimpleNamespace(transient_ping_pong_buffers=nullcontext)

    def encode(prompt, *, keyframes=(), references=()):
        calls.encoder.append(prompt)
        return f"device rows of {prompt}", torch.tensor([len(prompt)])

    def read(tensor):
        calls.read.append(tensor)
        return f"host copy of {tensor}"

    def upload(rows, *, device):
        calls.upload.append(rows)
        return f"upload of {rows} to {device}"

    monkeypatch.setattr(pm, "local_device_to_torch", read)
    monkeypatch.setattr(pm, "bf16_tensor", upload)
    fake = SimpleNamespace(
        _prompt_reuse=kept,
        _warm_encoder_layers=None,
        mesh_device="mesh",
        encoder_ccl_manager=managers,
        vae_ccl_manager=managers,
        _encode_prompt_device=encode,
        _log=lambda message: None,
    )
    return fake, calls


def test_third_request_of_a_prompt_uploads_the_rows_kept_from_its_second(monkeypatch):
    fake, calls = _fake_pipeline(monkeypatch, kept={})

    first = pm.MiniMaxH3Pipeline.encode_prompt(fake, "a cat")
    assert (calls.encoder, calls.read, calls.upload) == (["a cat"], [], [])  # a first request pays nothing extra

    second = pm.MiniMaxH3Pipeline.encode_prompt(fake, "a cat")
    assert (calls.encoder, calls.read) == (["a cat"] * 2, ["device rows of a cat"])
    assert first[0] == second[0] == "device rows of a cat"

    third = pm.MiniMaxH3Pipeline.encode_prompt(fake, "a cat")
    assert calls.encoder == ["a cat"] * 2  # no third encoder pass
    assert third[0] == "upload of host copy of device rows of a cat to mesh"
    assert torch.equal(third[1], first[1])
    assert calls.read == ["device rows of a cat"]


@pytest.mark.parametrize(
    "change",
    [
        {"kept": None},  # MINIMAX_H3_PROMPT_REUSE=0
        {"keyframes": ("image",)},
        {"references": ("reference",)},
        {"warm_layers": 2},  # a reduced warm-up pass gives other rows
    ],
)
def test_other_requests_run_the_encoder_every_time(monkeypatch, change):
    fake, calls = _fake_pipeline(monkeypatch, kept=change.get("kept", {}))
    fake._warm_encoder_layers = change.get("warm_layers")
    kwargs = {key: change[key] for key in ("keyframes", "references") if key in change}
    for _ in range(3):
        pm.MiniMaxH3Pipeline.encode_prompt(fake, "a cat", **kwargs)
    assert (len(calls.encoder), calls.read, calls.upload) == (3, [], [])


def test_the_prompt_unused_longest_goes_first(monkeypatch):
    fake, calls = _fake_pipeline(monkeypatch, kept={})
    for prompt in ("old", "old", "hot", "hot"):
        pm.MiniMaxH3Pipeline.encode_prompt(fake, prompt)
    pm.MiniMaxH3Pipeline.encode_prompt(fake, "old")  # a use moves it behind "hot"
    for index in range(pm._PROMPT_REUSE_ENTRIES - 1):
        pm.MiniMaxH3Pipeline.encode_prompt(fake, f"new {index}")
    assert list(fake._prompt_reuse) == ["old", "new 0", "new 1", "new 2"]
    assert len(calls.upload) == 1
    pm.MiniMaxH3Pipeline.encode_prompt(fake, "hot")  # dropped, so it starts over
    assert calls.encoder[-1] == "hot" and len(calls.upload) == 1

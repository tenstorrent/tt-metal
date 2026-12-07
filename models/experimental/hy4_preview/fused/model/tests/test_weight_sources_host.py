# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The line a build logs about where its weights came from (DecodeModel._log_sources), for both expert orders.

Host only: the method reads four members of the model and the modules' resolved roots, so it is called on a stand-in.
What it must say: that the decode side's own weights are converted from the checkpoint at the build (no cache of
converted decode weights is read), and the directory each kind of expert file is loaded from: with shared layers
(the serving form) only the dense FFN of layer 0 comes from the format-1 container ($HY4_MOE_STREAMS), every MoE
layer from the shared-order files, handed in or the model's own.
"""

from __future__ import annotations

from types import SimpleNamespace

from loguru import logger

from models.experimental.hy4_preview.fused.moe import prepare as MP
from models.experimental.hy4_preview.fused.moe import shared as MS
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel


def logged(model, layers):
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), format="{message}")
    try:
        DecodeModel._log_sources(model, layers)
    finally:
        logger.remove(sink)
    (line,) = [text.strip() for text in lines if "weight sources" in text]
    return line


def test_the_shared_order_names_both_containers(monkeypatch):
    monkeypatch.setenv("HY4_HF_MODEL", "/somewhere/checkpoint")
    handed = {n: (object(), object()) for n in range(1, 46)}
    line = logged(SimpleNamespace(expert_order="shared", shared_streams=handed, mlp_split="tp8g4"), 78)
    assert "of 78 layers converted from the checkpoint /somewhere/checkpoint at this build" in line
    assert "no cache of converted decode weights is read" in line
    assert f"the dense FFN of layer 0 from {MP.DEFAULT_OUT};" in line
    assert f"45 handed in (the tensors the prefill stack reads too), 32 of this model's own from {MS.ROOT}" in line


def test_the_present_order_names_one_container(monkeypatch):
    monkeypatch.setenv("HY4_HF_MODEL", "/somewhere/checkpoint")
    line = logged(SimpleNamespace(expert_order="present", shared_streams={}, mlp_split="tp8g4"), 6)
    assert f"every layer's streams (split tp8g4; layer 0: the dense FFN, tp32) from {MP.DEFAULT_OUT}" in line
    assert MS.ROOT not in line or MS.ROOT == MP.DEFAULT_OUT

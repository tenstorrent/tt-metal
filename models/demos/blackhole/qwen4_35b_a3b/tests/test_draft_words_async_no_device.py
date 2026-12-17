# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the D-749 R4 getters of the mesh drafter (K-H contract): ``MeshDrafter.words_dev`` (the persistent words tensor, fixed address), ``words_async`` / ``DraftOutput.start`` (the non-blocking D2H + event the output's ``read``
then consumes) and the word layout the verify side gathers from (word ``j B + u`` = proposal ``j + 1`` of lane u). Fake reads / events: no device ops."""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import DraftOutput
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import MeshDrafter

B, K = 4, 7
WORDS = torch.arange(100, 132, dtype=torch.int64).reshape(1, 1, 1, 32)  # word j * B + u = 100 + j * B + u


def out_with(calls, ra=True):
    def rd(t):
        calls.append("rd")
        return WORDS

    def start(t):
        calls.append("ra")
        return ("host", "event")

    def finish(p):
        calls.append(f"rf:{p[1]}")
        return WORDS

    return DraftOutput("w", B, K, np.ones(B, bool), rd, start if ra else None, finish if ra else None)


def test_read_layout_is_word_j_b_plus_u():
    calls = []
    d, nv = out_with(calls).read()
    assert calls == ["rd"] and d.shape == (B, K) and nv.tolist() == [K] * B
    for u in range(B):
        for j in range(K):
            assert (
                d[u, j] == WORDS.reshape(-1)[j * B + u]
            )  # proposal j + 1 of lane u (ids4[(j + 1) B + u] = words[j B + u])


def test_start_then_read_waits_on_the_event_only():
    calls = []
    o = out_with(calls)
    assert o.start() == ("host", "event") and o.start() == ("host", "event")  # idempotent: one enqueue
    d, _ = o.read()
    assert calls == ["ra", "rf:event"] and d[0, 0] == 100
    o.read()  # consumed: the next read is the plain blocking one
    assert calls == ["ra", "rf:event", "rd"]


def test_start_without_an_async_placement_says_so():
    o = out_with([], ra=False)
    try:
        o.start()
    except RuntimeError as e:
        assert "no async read" in str(e)
    else:
        raise AssertionError("start() without read_async must raise")


def bare():
    return MeshDrafter.__new__(MeshDrafter)  # the getters touch ``words`` / ``_last_out`` only


def test_words_dev_getter():
    m = bare()
    m.words = {}
    try:
        m.words_dev()
    except RuntimeError as e:
        assert "trace=True" in str(e)
    else:
        raise AssertionError("an untraced drafter has no persistent words")
    m.words = {7: "T7"}
    assert m.words_dev() == "T7" and m.words_dev(7) == "T7"
    m.words = {7: "T7", 5: "T5"}
    assert m.words_dev(5) == "T5"
    try:
        m.words_dev()
    except ValueError as e:
        assert "[5, 7]" in str(e)
    else:
        raise AssertionError("two Ks: the caller must name one")


def test_words_async_getter():
    m = bare()
    try:
        m.words_async()
    except RuntimeError as e:
        assert "no round yet" in str(e)
    else:
        raise AssertionError("words_async before a round must raise")
    calls = []
    m._last_out = out_with(calls)
    assert m.words_async() == ("host", "event") and calls == ["ra"]
    m._last_out.read()
    assert calls == ["ra", "rf:event"]

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""SP4 determinism harness (ttnn/prefill/sp4_det.py), CPU only: a fake model whose SP4 batch can be intrinsically non-deterministic or can read a lazily created constant that a decode replay overwrites
when (and only when) the constant was allocated after the trace captures."""

import os
from types import SimpleNamespace

import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry, reset_gate, sp4_det  # noqa: E402


class FT:
    def __init__(self, shape, addr=0):
        self.data, self.addr, self.shape = torch.zeros(shape), addr, tuple(shape)

    def buffer_address(self):
        return self.addr


class Model:
    def __init__(self):
        self.layers = [
            SimpleNamespace(kind="gdn", mix=SimpleNamespace(state=FT((2, 4)), ring=[FT((2, 2, 2)) for _ in range(4)])),
            SimpleNamespace(
                kind="qsa",
                mix=SimpleNamespace(chain=SimpleNamespace(kv=FT((1, 3, 2)), idx=FT((3, 1, 2)), ring=FT((1, 3, 2)))),
            ),
        ]
        self.parts, self.opts, self.captured, self.calls = SimpleNamespace(ple=None), SimpleNamespace(live=2), False, 0


class IO:
    def __init__(self):
        self._const = {}


@pytest.fixture
def det(monkeypatch):
    m, io, hazard = Model(), IO(), {"alias": False, "noise": False}

    def prefill(model, prompts, *, driver, io, mode_, strict):
        model.calls += 1
        if ("own", 0) not in io._const:  # the lazy constant, created at the first SP4 batch
            c = FT((1, 2), addr=777)
            c.data.fill_(1.0)
            c.post_capture = model.captured
            io._const[("own", 0)] = c
        own = float(io._const[("own", 0)].data.sum())
        for i, (_, t) in enumerate(reset_gate.state_tensors(model)):
            t.data.fill_(own + len(prompts[0]) + i)
        if hazard["noise"]:
            m.layers[0].mix.state.data[0, 2] += model.calls  # one lane of the GDN state differs every batch
        return SimpleNamespace(first=[int(own), len(prompts[0])])

    def feed(model, prompts, io):
        model.captured = True

    def window(model, io, n, steps):
        for c in io._const.values():  # a replay overwrites persistent tensors that were allocated after the captures
            if hazard["alias"] and getattr(c, "post_capture", False):
                c.data.fill_(5.0)
        return 1.0

    monkeypatch.setattr(entry, "prefill_batch", prefill)
    monkeypatch.setattr(entry, "_feed_plain", feed)
    monkeypatch.setattr(entry, "_decode_window", window)
    monkeypatch.setattr(reset_gate, "shards", lambda t: [t.data.clone()])
    return m, io, hazard


def run(m, io, order):
    recs = []
    return sp4_det.run(m, None, io, [4, 8], order=order, rec=lambda **k: recs.append(k)), recs


def test_everything_deterministic(det):
    m, io, _ = det
    v, recs = run(m, io, "feed_first")
    assert v["sp4_deterministic"] and v["stable_across_decode"] and not v["consts_changed_by_feed_and_window"]
    assert v["persist_late"] == []
    assert (
        [r["ev"] for r in recs].count("sp4_det_round") == 8
        and recs[0]["consts_new"] == {"('own', 0)": ((1, 2), 777)}
        and recs[1]["consts_new"] == {}
    )


def test_a_constant_allocated_after_the_captures_is_overwritten_by_the_window_and_changes_the_next_batch(det):
    m, io, hazard = det
    hazard["alias"] = True
    v, _ = run(m, io, "feed_first")
    assert not v["stable_across_decode"] and v["consts_changed_by_feed_and_window"] == ["('own', 0)"]
    assert all(c["A"] == "equal" for c in v["cells"].values())  # the A pair is intact: nothing replayed between them
    assert v["cells"][4]["AB"]["first_tokens_differ"] and v["cells"][4]["AB"]["kinds"]["gdn_state"] == 1


def test_the_same_constant_allocated_before_the_captures_is_safe(det):
    m, io, hazard = det
    hazard["alias"] = True
    v, _ = run(m, io, "sp4_first")
    assert v["sp4_deterministic"] and v["stable_across_decode"] and not v["consts_changed_by_feed_and_window"]


def test_intrinsic_nondeterminism_names_the_tensor_device_and_lane(det):
    m, io, hazard = det
    hazard["noise"] = True
    v, _ = run(m, io, "sp4_first")
    a = v["cells"][4]["A"]
    assert (
        not v["sp4_deterministic"]
        and a["first"] == dict(tensor="L0.gdn_state", device=0, lanes=[2])
        and a["kinds"] == {"gdn_state": 1}
    )


def test_bad_order(det, expect_error):
    m, io, _ = det
    with expect_error(ValueError, "x"):
        sp4_det.run(m, None, io, [4], order="x", rec=lambda **k: None)

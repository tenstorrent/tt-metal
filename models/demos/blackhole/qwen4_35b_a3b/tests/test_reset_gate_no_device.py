# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Gate R harness (ttnn/prefill/reset_gate.py), CPU only: a fake model whose reset obeys QWEN4_RESET; the verdict must pass for a correct device reset and fail for a missed ring slot,
a moved buffer address and a changed token."""

import os
from types import SimpleNamespace

import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

from models.demos.blackhole.qwen4_35b_a3b.ttnn import reset_fast  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import reset_gate as rg  # noqa: E402


class FT:
    def __init__(self, shape, dtype, addr):
        self.data, self.addr = torch.zeros(shape, dtype=dtype), addr

    def buffer_address(self):
        return self.addr


class GModel:
    def __init__(self, bug=None):
        a = iter(range(1000, 100000, 64))
        gdn = SimpleNamespace(
            state=FT((2, 4), torch.float32, next(a)), ring=[FT((2, 2), torch.bfloat16, next(a)) for _ in range(4)]
        )
        qsa = SimpleNamespace(
            chain=SimpleNamespace(**{k: FT((3, 2), torch.bfloat16, next(a)) for k in ("kv", "idx", "ring")})
        )
        self.layers = [SimpleNamespace(kind="gdn", mix=gdn), SimpleNamespace(kind="qsa", mix=qsa)]
        self.parts, self.opts, self.bug, self.resets = (
            SimpleNamespace(ple=None),
            SimpleNamespace(live=2, users=4),
            bug,
            [],
        )

    def reset_state(self):
        mode = os.environ[reset_fast.ENV]
        self.resets.append((mode, os.environ.get(reset_fast.METHOD_ENV)))
        for name, t in rg.state_tensors(self):
            if mode == "device" and self.bug == "ring" and name.endswith("gdn_ring3"):
                continue  # the new reset forgot a conv-ring slot
            t.data.zero_()
            if mode == "device" and self.bug == "addr" and name.endswith("qsa_kv"):
                t.addr += 64  # the new reset reallocated a buffer
        reset_fast.STATS["fill"] += 1

    def can_pipeline(self, pos, steps):
        return True

    def checksum(self):
        return int(sum(float(t.data.float().sum()) * (i + 1) for i, (_, t) in enumerate(rg.state_tensors(self))) * 8)

    def decode_pipelined(self, tokens, pos0, steps):
        cs = self.checksum()
        for _, t in rg.state_tensors(self):
            t.data.add_(0.5)  # decode advances every state tensor
        return [SimpleNamespace(tokens=torch.tensor([cs + i, pos0])) for i in range(steps)]


@pytest.fixture
def gate(monkeypatch):
    def feed(model, prompts, io):
        model.reset_state()  # the decode feed resets in the current mode first
        for _, t in rg.state_tensors(model):
            t.data.add_(1.5)  # the feed accumulates on top of the reset state: a leftover shows in the tokens

    def prefill(model, prompts, *, driver, io, mode_, strict):
        model.reset_state()
        for i, (name, t) in enumerate(rg.state_tensors(model)):
            if not name.endswith("gdn_ring3"):  # a slot the prefill does not write keeps whatever the reset left
                t.data.fill_(0.25 * (i + 1))
        return SimpleNamespace(first=[7, 9])

    monkeypatch.setattr(entry, "_feed_plain", feed)
    monkeypatch.setattr(entry, "prefill_batch", prefill)
    monkeypatch.setattr(rg, "shards", lambda t: [t.data.clone()])
    monkeypatch.setattr(reset_fast, "STATS", {"fill": 0, "zeros_like_copy": 0, "fallback": 0})
    monkeypatch.setenv(reset_fast.ENV, "host")
    monkeypatch.delenv(reset_fast.METHOD_ENV, raising=False)


def run(model):
    recs = []
    return rg.run(model, None, None, 8, steps=4, repeats=2, rec=lambda **k: recs.append(k)), recs


def test_correct_device_reset_passes_and_the_environment_is_restored(gate):
    m = GModel()
    v, recs = run(m)
    assert (
        v["pass"]
        and v["digests_equal"]
        and v["all_zero"]
        and v["dirty_ok"]
        and v["addr_same"]
        and v["tokens_equal"]
        and v["tokens_equal_copy"]
        and v["host_repeat_equal"]
    )
    assert (
        v["tensors"] == 1 + 4 + 3
        and [r["mode"] for r in recs[:-1]] == ["host", "device", "device_copy", "host"]
        and recs[-1] == v
    )
    assert (os.environ[reset_fast.ENV], reset_fast.METHOD_ENV in os.environ) == ("host", False)
    assert ("device", "copy") in m.resets and ("device", None) in m.resets  # the forced-copy mode ran
    assert all(
        set(r["dirty_nonzero"]) == {"L0.gdn_state", "L0.gdn_ring0", "L1.qsa_kv", "L1.qsa_idx", "L1.qsa_ring"}
        for r in recs[:-1]
    )


def test_a_missed_ring_slot_fails_digest_zero_and_tokens(gate):
    v, _ = run(GModel(bug="ring"))
    assert (
        not v["pass"]
        and not v["digests_equal"]
        and v["differing"] == ["L0.gdn_ring3"]
        and not v["all_zero"]
        and v["tokens_equal"] is False
    )


def test_a_moved_buffer_fails_the_address_check_only(gate):
    v, _ = run(GModel(bug="addr"))
    assert not v["pass"] and not v["addr_same"] and v["digests_equal"] and v["all_zero"] and v["tokens_equal"]


def test_nondeterministic_sp4_route_is_report_only_the_feed_route_decides(gate, monkeypatch):
    n = iter(range(100))
    real = entry.prefill_batch

    def noisy(model, prompts, **k):
        pf = real(model, prompts, **k)
        pf.first = [next(n), 9]  # SP4 route differs run to run
        return pf

    monkeypatch.setattr(entry, "prefill_batch", noisy)
    v, _ = run(GModel())
    assert (
        v["pass"]
        and v["tokens_equal"]
        and v["host_repeat_equal"]
        and v["sp4_host_repeat_equal"] is False
        and v["sp4_tokens_equal"] is False
    )
    assert any("SP4 route" in x for x in v["notes"])


def test_nondeterministic_feed_route_control_fails_the_verdict(gate, monkeypatch):
    n = iter(range(100))
    monkeypatch.setattr(
        GModel, "decode_pipelined", lambda self, tokens, pos0, steps: [SimpleNamespace(tokens=torch.tensor([next(n)]))]
    )
    v, _ = run(GModel())
    assert not v["pass"] and v["host_repeat_equal"] is False and any("CONTROL" in x for x in v["notes"])


def test_zero_dirty_state_is_not_accepted(gate, monkeypatch):
    monkeypatch.setattr(entry, "_feed_plain", lambda m, p, io: 0.0)  # nothing dirties the state
    monkeypatch.setattr(
        GModel, "decode_pipelined", lambda self, t, p, st: [SimpleNamespace(tokens=torch.tensor([1, p]))]
    )
    v, _ = run(GModel())
    assert not v["dirty_ok"] and not v["pass"]


def test_where_names_the_first_difference():
    a = ([1, 2], [[5, 6], [7, 8]])
    assert rg.where(a, a) == "equal"
    assert rg.where(a, ([1, 3], a[1])) == "first token, lanes [1]"
    assert rg.where(a, (a[0], [[5, 6], [7, 9]])) == "window step 1, lanes [1]"


def test_where_in_the_verdict_for_the_sp4_route(gate, monkeypatch):
    n = iter(range(100))
    real = entry.prefill_batch

    def noisy(model, prompts, **k):
        pf = real(model, prompts, **k)
        pf.first = [next(n), 9]
        return pf

    monkeypatch.setattr(entry, "prefill_batch", noisy)
    v, recs = run(GModel())
    assert v["sp4_where"]["host#3"] == "first token, lanes [0]" and v["feed_where"] == {
        "device#1": "equal",
        "device_copy#2": "equal",
        "host#3": "equal",
    }
    assert all(len(r["sp4_first"]) == 2 for r in recs[:-1])


def test_classes_split_live_and_dead_lanes_over_all_steps():
    a = ([1, 2], [[5, 6, 7, 8], [5, 6, 7, 8], [5, 6, 7, 8]])
    b = (
        [1, 3],
        [[5, 6, 7, 9], [5, 6, 7, 8], [5, 9, 7, 9]],
    )  # lane 3 (dead at live=2) differs at steps 0 and 2, lane 1 (live) at step 2
    c = rg.classes(a, b, 2)
    assert c["dead"] == dict(steps=[0, 2], lanes=[3], of_steps=3, first_token_lanes=[])
    assert c["live"] == dict(steps=[2], lanes=[1], of_steps=3, first_token_lanes=[1])
    assert (
        rg.classes(a, a, 2)["live"]["steps"] == [] and rg.classes((None, a[1]), (None, a[1]), 2)["dead"]["lanes"] == []
    )


def test_verdict_has_classes_for_every_pair_and_route(gate, monkeypatch):
    v, _ = run(GModel())
    assert sorted(v["feed_classes"]) == ["0-1", "0-2", "0-3", "1-2", "1-3", "2-3"] and sorted(
        v["sp4_classes"]
    ) == sorted(v["feed_classes"])
    assert all(not c["live"]["steps"] and not c["dead"]["steps"] for c in v["feed_classes"].values())


def test_digest_tells_minus_zero_from_zero_and_the_raw_bits():
    z, nz = rg.digest(torch.tensor([0.0, 0.0], dtype=torch.bfloat16))
    m, nm = rg.digest(torch.tensor([-0.0, 0.0], dtype=torch.bfloat16))
    assert nz == 0 and nm == 1 and z != m
    assert rg.digest(torch.ones(4, dtype=torch.float32))[1] == 4


def test_plain_model_only(expect_error):
    with expect_error(SystemExit, "plain Qwen4Model only"):
        rg.run(SimpleNamespace(feed_prompts=None), None, None, 8)

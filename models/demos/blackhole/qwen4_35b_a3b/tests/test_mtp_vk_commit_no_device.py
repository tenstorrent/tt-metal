# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP6 k >= 2 commit swap (``mtp_vk.advance_committer`` and the ``MtpVkModel`` commit seam): the one-program ``gdn_commit`` advance index (b2-gdn, COMMIT_ADVANCE_DESIGN.md section 4) vs the per-layer
where chain, with a fake ``gdn_commit`` (probe absent / present) and fake layers; no device. The kernel and the real probe land later: until then the loud k = 1-only error stays."""
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_vk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit


class _Layer:
    def __init__(self, kind):
        self.kind, self.mix, self.commits = kind, object(), 0

    def commit_vk(self):
        self.commits += 1


class _Committer:
    def __init__(self, shards, mesh, k=1):
        self.shards, self.mesh, self.k, self.calls = shards, mesh, k, []

    def set_advance(self, n):
        self.calls.append(("set_advance", np.asarray(n).tolist()))

    def run(self):
        self.calls.append(("run",))


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv(gdn_commit.ENV, "1")
    monkeypatch.setattr(gdn_commit, "GdnCommit", _Committer, raising=True)
    monkeypatch.setattr(
        gdn_commit,
        "advance_api",
        lambda: {"version": 1, "max_k": 3, "enabled": True, "kernel_k": (1, 2, 3)},
        raising=False,
    )


def test_flag_off_keeps_the_where_chain(monkeypatch):
    monkeypatch.delenv(gdn_commit.ENV, raising=False)
    assert mtp_vk.advance_committer([_Layer("gdn")], object(), 2) is None


def test_probe_absent_keeps_the_loud_k1_only_error(monkeypatch, expect_error):
    monkeypatch.setenv(gdn_commit.ENV, "1")
    monkeypatch.delattr(gdn_commit, "advance_api", raising=False)
    with expect_error(ValueError, match="k = 1 only"):
        mtp_vk.advance_committer([_Layer("gdn")], object(), 2)


def test_probe_with_a_smaller_max_k_is_refused(monkeypatch, api, expect_error):
    monkeypatch.setattr(gdn_commit, "advance_api", lambda: {"version": 1, "max_k": 1}, raising=False)
    with expect_error(ValueError, match="k = 1 only"):
        mtp_vk.advance_committer([_Layer("gdn")], object(), 2)


@pytest.mark.parametrize("k", [2, 3])
def test_committer_is_built_for_the_gdn_layers_only_at_k(api, k):
    layers = [_Layer("gdn"), _Layer("qsa"), _Layer("gdn"), _Layer("gdn")]
    mesh = object()
    c = mtp_vk.advance_committer(layers, mesh, k)
    assert c.k == k and c.mesh is mesh and c.shards == [layers[0].mix, layers[2].mix, layers[3].mix]


def _model(committer, layers, k, B):
    m = mtp_vk.MtpVkModel.__new__(mtp_vk.MtpVkModel)
    m.committer, m.layers, m.K, m.B = committer, layers, k, B
    m.vk = SimpleNamespace(
        derive_masks=lambda: None, set_adv=lambda adv: setattr(m, "adv_seen", np.asarray(adv).tolist())
    )
    m.ple_lane, m._pending, m._write0_pos = None, True, None
    m.opts, m.driver = SimpleNamespace(use_trace=False), None
    m._ph = lambda name, t: t
    return m


@pytest.mark.parametrize("B,k", [(4, 2), (4, 3), (8, 2), (8, 3)])
def test_commit_with_the_committer_sets_the_advance_and_runs_one_program(B, k):
    layers = [_Layer("gdn") for _ in range(3)]
    c = _Committer([], None, k)
    m = _model(c, layers, k, B)
    adv = (np.arange(B) % (k + 1)) + 1  # every n in 1..k+1 occurs
    m.commit(np.zeros(B, dtype=np.int64), adv)
    assert c.calls == [
        ("set_advance", adv.tolist()),
        ("run",),
    ]  # one set + one launch, the verdict's adv untouched (n = adv)
    assert m.adv_seen == adv.tolist() and all(layer.commits == 0 for layer in layers)  # no per-layer where chain
    assert m._pending is False


@pytest.mark.parametrize("B,k", [(4, 2), (8, 3)])
def test_commit_without_the_committer_runs_the_per_layer_chain(B, k):
    layers = [_Layer("gdn") for _ in range(3)]
    m = _model(None, layers, k, B)
    m.commit(np.zeros(B, dtype=np.int64), np.ones(B, dtype=np.int64))
    assert [layer.commits for layer in layers] == [1, 1, 1]


def test_second_commit_without_a_round_is_refused(expect_error):
    m = _model(None, [_Layer("gdn")], 2, 4)
    m.commit(np.zeros(4, dtype=np.int64), np.ones(4, dtype=np.int64))
    with expect_error(RuntimeError, match="no uncommitted round"):
        m.commit(np.zeros(4, dtype=np.int64), np.ones(4, dtype=np.int64))

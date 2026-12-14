# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the synthetic expert bank and its streaming builder (tt/expert_bank.py) on a shrunk config. No device.

  * a built bank serves exactly SyntheticM4Weights' routed experts (HF layout; verify());
  * distinct experts N: the bank holds N experts and expert e reuses e % N (decode's rule);
  * BankedSyntheticM4Weights == SyntheticM4Weights for routed, shared and dense FFN weights;
  * the streaming builder (full-model start, reports/07): builds in consumption order, ranks wait on .done, a layer is
    deleted only after its wcache `.complete` marker AND every rank's `.used` marker; STREAM_STOP ends it; a builder
    failure writes STREAM_FAILED, which a waiting rank raises; cache-only skips layers whose wcache is complete.
Synthetic-only by nature (real weights load from a tilized cache instead).
"""

from __future__ import annotations

import threading
import time

import pytest
import torch

from models.demos.minimax_m4.reference.m4ref import SyntheticM4Weights
from models.demos.minimax_m4.tt import expert_bank as eb

SEED = 51


@pytest.fixture
def cfg(m4_small_cfg):
    return m4_small_cfg


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_bank_matches_synthetic(cfg, tmp_path):
    p = eb.build(cfg, SEED, 4, root=tmp_path, workers=2)
    assert p.with_suffix(".done").exists()
    eb.verify(cfg, SEED, 4, root=tmp_path)  # raises on any mismatch
    bank, w = eb.ExpertBank(cfg, SEED, 4, root=tmp_path, build_if_missing=False), SyntheticM4Weights(cfg, SEED)
    for e in (0, 5, 383):
        assert _same(bank.logical(e), w.ffn_expert(4, "routed_", e))
        hf = bank.hf(e)
        assert hf["w1"].shape == (cfg.moe_inter, cfg.hidden) and hf["w2"].shape == (cfg.hidden, cfg.moe_inter)


def test_distinct_experts_bank(cfg, tmp_path):
    eb.build(cfg, SEED, 4, root=tmp_path, workers=2, distinct=8)
    bank = eb.ExpertBank(cfg, SEED, 4, root=tmp_path, build_if_missing=False, distinct=8)
    assert bank.n == 8 and eb.bank_path(tmp_path, SEED, 4, distinct=8).name == "seed51_L4_d8.bf16"
    w = SyntheticM4Weights(cfg, SEED)
    for e in (3, 11, 383):
        assert _same(bank.logical(e), w.ffn_expert(4, "routed_", e % 8))


def test_banked_weights_equal_synthetic(cfg, tmp_path, monkeypatch):
    monkeypatch.delenv("M4_SYNTHETIC_DISTINCT_EXPERTS", raising=False)
    bw = eb.BankedSyntheticM4Weights(cfg, seed=SEED, layers=[0, 4], root=tmp_path)
    w = SyntheticM4Weights(cfg, SEED)
    assert set(bw.banks) == {4}  # dense L0 has no routed experts
    assert _same(bw.ffn_expert(4, "routed_", 77), w.ffn_expert(4, "routed_", 77))
    assert _same(bw.ffn_expert(4, "shared_"), w.ffn_expert(4, "shared_"))
    assert _same(bw.ffn_expert(0, ""), w.ffn_expert(0, ""))


def test_wcache_markers(tmp_path):
    d = tmp_path / "layer4"
    assert not eb.wcache_layer_complete(d)
    eb.mark_wcache_layer_complete(d)  # no dir: no marker
    assert not eb.wcache_layer_complete(d)
    d.mkdir()
    eb.mark_wcache_layer_complete(d)
    assert eb.wcache_layer_complete(d) and not list(d.glob("*.tmp"))
    assert not eb.wcache_layer_complete(None)


def test_wait_for_bank_raises_on_builder_failure(tmp_path, expect_error):
    (tmp_path / eb.STREAM_FAILED).write_text("boom\n")
    with expect_error(RuntimeError, "STREAMING BUILDER FAILED"):
        eb.wait_for_bank(eb.bank_path(tmp_path, SEED, 4), 4, poll=0.01)


def test_stream_builder_lifecycle(cfg, tmp_path):
    root, wc = tmp_path / "bank", tmp_path / "wcache"
    logs = []
    th = threading.Thread(
        target=eb.stream,
        kwargs=dict(
            cfg=cfg,
            seed=SEED,
            layers=[0, 4, 5],
            root=root,
            wcache_dir=wc,
            users=1,
            headroom_gb=0.0,
            wcache_gb=0.0,
            poll=0.05,
            workers=2,
            log=logs.append,
        ),
        daemon=True,
    )
    th.start()
    w = eb.BankedSyntheticM4Weights(cfg, seed=SEED, layers=[0, 4, 5], root=root, stream=True)
    assert w.stream_layers == {4, 5} and w.banks == {}
    ref = SyntheticM4Weights(cfg, SEED)
    for l in (4, 5):
        assert _same(w.ffn_expert(l, "routed_", 9), ref.ffn_expert(l, "routed_", 9))  # waits on .done
        p = eb.bank_path(root, SEED, l)
        w.layer_done(l)  # rank releases the bank and writes its .used marker
        assert list(p.parent.glob(p.name + ".used.*"))
        assert p.exists(), "bank must survive until the wcache layer is complete"
        (wc / f"layer{l}").mkdir(parents=True)
        eb.mark_wcache_layer_complete(wc / f"layer{l}")
        t0 = time.time()
        while p.exists() and time.time() - t0 < 60:
            time.sleep(0.05)
        assert not p.exists(), f"L{l} bank not deleted after .complete + .used"
    th.join(60)
    assert not th.is_alive()
    assert any("stream builder DONE: deleted [4, 5]" in m for m in logs), logs[-3:]


def test_stream_stop_file_and_cache_only(cfg, tmp_path):
    root, wc = tmp_path / "bank", tmp_path / "wcache"
    (wc / "layer4").mkdir(parents=True)
    eb.mark_wcache_layer_complete(wc / "layer4")
    stop = tmp_path / "STREAM_STOP"
    logs = []
    th = threading.Thread(
        target=eb.stream,
        kwargs=dict(
            cfg=cfg,
            seed=SEED,
            layers=[4, 5],
            root=root,
            wcache_dir=wc,
            users=1,
            headroom_gb=0.0,
            wcache_gb=0.0,
            poll=0.05,
            workers=2,
            stop_file=stop,
            log=logs.append,
            cache_only=True,
        ),
        daemon=True,
    )
    th.start()
    done5 = eb.bank_path(root, SEED, 5).with_suffix(".done")
    t0 = time.time()
    while not done5.exists() and time.time() - t0 < 60:
        time.sleep(0.05)
    assert done5.exists() and not eb.bank_path(root, SEED, 4).exists(), "cache-only must skip the cached L4"
    stop.touch()
    th.join(30)
    assert not th.is_alive(), "STREAM_STOP must end the builder"
    assert any("skip L4" in m for m in logs)

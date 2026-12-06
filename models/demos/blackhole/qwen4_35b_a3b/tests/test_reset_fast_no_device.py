# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_RESET=device`` (ttnn/reset_fast.py), CPU only: every reset site zeroes its tensors on the device (no host tensor, no host-to-device copy) in device mode and keeps the old upload in host mode (default)."""

import os
from types import SimpleNamespace

import pytest
import torch

os.environ.pop("TT_VISIBLE_DEVICES", None)

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as layer_mod  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2, reset_fast  # noqa: E402


class T:
    """A fake device tensor: dtype / layout / memory config / shape."""

    def __init__(self, name, shape=(1, 2, 8, 4), layout="TILE", mem="DRAM"):
        self.name, self.shape, self.layout, self._mem, self.dtype = name, shape, layout, mem, "bf16"

    def memory_config(self):
        return self._mem


@pytest.fixture
def ops(monkeypatch):
    """Records every ttnn call the reset sites may make; ``refuse`` = layouts whose fill raises (the op validates and refuses)."""
    log, refuse = [], set()
    monkeypatch.setattr(reset_fast, "_method", {})
    monkeypatch.setattr(reset_fast, "STATS", {"fill": 0, "zeros_like_copy": 0, "fallback": 0})

    def fill(t, v, output_tensor=None):
        assert v == 0.0 and output_tensor is t  # in place, +0.0
        if t.layout in refuse:
            raise RuntimeError("TT_FATAL: fill refuses this layout")
        log.append(("fill", t.name))

    monkeypatch.setattr(ttnn, "fill", fill)
    monkeypatch.setattr(
        ttnn, "zeros_like", lambda t, memory_config=None: (log.append(("zeros_like", t.name)), T("z:" + t.name))[1]
    )
    monkeypatch.setattr(ttnn, "copy", lambda src, dst: log.append(("copy", src.name, dst.name)))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: log.append(("dealloc", t.name)))
    monkeypatch.setattr(ttnn, "from_torch", lambda *a, **k: (log.append(("from_torch",)), "host")[1])
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda h, d: log.append(("h2d", d.name)))
    monkeypatch.setattr(gdn_p3, "write_state", lambda *a, **k: log.append(("write_state",)))
    return log, refuse


def host_calls(log):
    return [e for e in log if e[0] in ("from_torch", "h2d", "write_state")]


def test_default_is_host_and_env_selects_device(monkeypatch):
    monkeypatch.delenv(reset_fast.ENV, raising=False)
    assert not reset_fast.device()
    monkeypatch.setenv(reset_fast.ENV, "device")
    assert reset_fast.device()
    monkeypatch.setenv(reset_fast.ENV, "host")
    assert not reset_fast.device()


def test_zero_fills_in_place_and_falls_back_per_layout(ops):
    log, refuse = ops
    assert reset_fast.zero_(T("a")) == "fill" and log == [("fill", "a")]
    refuse.add("RM")
    log.clear()
    t = T("kv", layout="RM")
    assert reset_fast.zero_(t) == "zeros_like_copy"
    assert log == [
        ("zeros_like", "kv"),
        ("copy", "z:kv", "kv"),
        ("dealloc", "z:kv"),
    ]  # the scratch zeros are freed, the buffer written is the original
    log.clear()
    assert (
        reset_fast.zero_(T("kv2", layout="RM")) == "zeros_like_copy" and ("fill", "kv2") not in log
    )  # remembered: no second failing fill
    assert reset_fast.zero_(T("b")) == "fill"  # other layouts still use fill
    assert reset_fast.STATS == {"fill": 2, "zeros_like_copy": 2, "fallback": 1}


def qsa_layer():
    chain = SimpleNamespace(kv=T("kv", layout="RM"), idx=T("idx"), ring=T("ring"))
    return SimpleNamespace(kind="qsa", mix=SimpleNamespace(chain=chain))


def test_qsa_reset_device_mode_has_no_host_tensor(ops, monkeypatch):
    log, _ = ops
    monkeypatch.setenv(reset_fast.ENV, "device")
    model_build.ConverterLayer.reset(qsa_layer())
    assert [e for e in log if e[0] == "fill"] == [("fill", "kv"), ("fill", "idx"), ("fill", "ring")] and not host_calls(
        log
    )


def test_qsa_reset_host_mode_is_the_old_upload(ops, monkeypatch):
    log, _ = ops
    monkeypatch.delenv(reset_fast.ENV, raising=False)
    model_build.ConverterLayer.reset(qsa_layer())
    assert [e for e in log if e[0] == "h2d"] == [("h2d", "kv"), ("h2d", "idx"), ("h2d", "ring")] and not [
        e for e in log if e[0] == "fill"
    ]


def gdn_shard(p3=True):
    return SimpleNamespace(rows=32, state=T("state"), ring=[T(f"ring{i}") for i in range(4)])


def test_gdn_reset_device_mode_zeroes_state_and_the_four_ring_slots(ops, monkeypatch):
    log, _ = ops
    monkeypatch.setenv(reset_fast.ENV, "device")
    layer_mod.GdnShard.reset(gdn_shard())
    assert [e[1] for e in log if e[0] == "fill"] == ["state", "ring0", "ring1", "ring2", "ring3"] and not host_calls(
        log
    )


def test_gdn_reset_with_an_init_state_keeps_the_host_path_even_in_device_mode(ops, monkeypatch):
    log, _ = ops
    monkeypatch.setenv(reset_fast.ENV, "device")
    monkeypatch.setattr(gdn_p3, "enabled", lambda: True)
    layer_mod.GdnShard.reset(gdn_shard(), init_state=torch.ones(32, 8, 128, 128))  # a non-zero state must be uploaded
    assert ("write_state",) in log and not [e for e in log if e[0] == "fill"]


def test_gdn_reset_host_mode_is_the_old_path(ops, monkeypatch):
    log, _ = ops
    monkeypatch.delenv(reset_fast.ENV, raising=False)
    monkeypatch.setattr(gdn_p3, "enabled", lambda: True)
    layer_mod.GdnShard.reset(gdn_shard())
    assert (
        ("write_state",) in log
        and len([e for e in log if e[0] == "h2d"]) == 4
        and not [e for e in log if e[0] == "fill"]
    )


def test_ple_lane_ring_reset(ops, monkeypatch):
    log, _ = ops
    lane = SimpleNamespace(ring=T("ple_ring"))
    monkeypatch.setenv(reset_fast.ENV, "device")
    mtp_v2.PleLaneRing.reset(lane)
    assert log == [("fill", "ple_ring")]
    log.clear()
    monkeypatch.delenv(reset_fast.ENV)
    mtp_v2.PleLaneRing.reset(lane)
    assert [e for e in log if e[0] == "h2d"] == [("h2d", "ple_ring")]


def test_reset_state_syncs_the_driver_only_in_device_mode(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Qwen4Model

    synced = []
    m = SimpleNamespace(
        layers=[],
        uses_ple=False,
        pos=5,
        _pos_fed=3,
        driver=SimpleNamespace(sync=lambda: synced.append(1)),
    )
    monkeypatch.delenv(reset_fast.ENV, raising=False)
    Qwen4Model.reset_state(m)
    assert synced == [] and m.pos == 0 and m._pos_fed is None
    monkeypatch.setenv(reset_fast.ENV, "device")
    Qwen4Model.reset_state(m)
    assert synced == [1]


def test_forced_copy_method_skips_fill_without_caching_a_fallback(ops, monkeypatch):
    log, _ = ops
    monkeypatch.setenv(reset_fast.METHOD_ENV, "copy")
    assert reset_fast.zero_(T("a")) == "zeros_like_copy" and ("fill", "a") not in log
    assert reset_fast.STATS["fallback"] == 0 and not reset_fast._method  # a measurement mode, not a refusal
    monkeypatch.delenv(reset_fast.METHOD_ENV)
    assert reset_fast.zero_(T("b")) == "fill"

# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_MOE_FRONT`` / ``QWEN4_EXPERTS_R1`` select the fused front (fp32 partials) / the fused routed tail for the model's MoeShard; the persistent
outputs alias across layers (CPU only)."""

from types import SimpleNamespace

from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F

SET = lambda mp, **kv: [
    mp.setenv(k, v) if v is not None else mp.delenv(k, raising=False) for k, v in kv.items()
]  # noqa: E731


def test_default_is_front_on_r1_off(monkeypatch):
    SET(monkeypatch, **{F.ENV: None, F.ENV + "_KEEP_STOCK": None, F.ENV_R1: None})
    o = F.block_opts()
    assert F.enabled() and not F.r1_enabled() and o.fused_front and not o.r1 and not o.front_keep_stock


def test_flags_off_is_the_stock_block(monkeypatch):
    SET(monkeypatch, **{F.ENV: "0", F.ENV_R1: None})
    o = F.block_opts()
    assert not (F.enabled() or F.r1_enabled() or o.fused_front or o.r1)
    assert F.experts_fidelity("HiFi4") == "HiFi4"


def test_front_on_is_fp32_front_without_the_stock_weights(monkeypatch):
    SET(monkeypatch, **{F.ENV: "1", F.ENV + "_KEEP_STOCK": None, F.ENV_R1: None})
    o = F.block_opts()
    assert o.fused_front and o.front_partial == "fp32" and not o.front_keep_stock and not o.r1
    SET(monkeypatch, **{F.ENV + "_KEEP_STOCK": "1"})
    assert F.block_opts().front_keep_stock


def test_r1_is_independent_of_the_front_and_needs_lofi(monkeypatch):
    SET(monkeypatch, **{F.ENV: "0", F.ENV_R1: "1"})
    o = F.block_opts()
    assert o.r1 and not o.fused_front and o.r1_trim == 1 / 0.9910
    assert F.experts_fidelity("HiFi4") == "LoFi" and F.experts_fidelity("HiFi2") == "HiFi2"
    SET(monkeypatch, **{F.ENV: "1"})
    assert F.block_opts().r1 and F.block_opts().fused_front


def test_share_outputs_aliases_the_first_layer(monkeypatch):
    freed = []
    monkeypatch.setattr(F.ttnn, "deallocate", freed.append)
    build = SimpleNamespace(shared={}, chip=2)
    mk = lambda tag: SimpleNamespace(  # noqa: E731
        front=SimpleNamespace(status=tag + "s", **{n: tag + n for n in F.OUTPUTS}), tail=SimpleNamespace(out=tag + "o")
    )
    b0, b1, b2 = mk("a"), mk("b"), mk("c")
    F.share_outputs(build, SimpleNamespace(front=None, tail=None))
    for b in (b0, b1, b2):
        F.share_outputs(build, b)
    assert sorted(freed) == sorted(
        [f"{t}{n}" for t in "bc" for n in F.OUTPUTS] + ["bo", "co"]
    )  # layers 1, 2 free their own
    assert (
        all(getattr(b.front, n) == "a" + n for b in (b1, b2) for n in F.OUTPUTS) and b1.tail.out == b2.tail.out == "ao"
    )
    assert (b1.front.status, b2.front.status) == ("bs", "cs")  # the status record stays per layer
    other = SimpleNamespace(
        shared=build.shared, chip=3
    )  # another slice model of the same build: its own tail output, the front's pool shared
    d = mk("d")
    F.share_outputs(other, d)
    assert d.tail.out == "do" and d.front.idx == "aidx"

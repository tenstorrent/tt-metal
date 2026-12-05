# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_MOE_FRONT`` selects the fused front (fp32 partials) for the model's MoeShard; the front's outputs alias across layers (CPU only)."""

from types import SimpleNamespace

from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F


def test_flag_off_is_the_stock_block(monkeypatch):
    monkeypatch.delenv(F.ENV, raising=False)
    assert not F.enabled() and not F.block_opts().fused_front
    monkeypatch.setenv(F.ENV, "0")
    assert not F.block_opts().fused_front


def test_flag_on_is_fp32_front_without_the_stock_weights(monkeypatch):
    monkeypatch.setenv(F.ENV, "1")
    monkeypatch.delenv(F.ENV + "_KEEP_STOCK", raising=False)
    o = F.block_opts()
    assert o.fused_front and o.front_partial == "fp32" and not o.front_keep_stock
    monkeypatch.setenv(F.ENV + "_KEEP_STOCK", "1")
    assert F.block_opts().front_keep_stock


def test_share_outputs_aliases_the_first_layer(monkeypatch):
    freed = []
    monkeypatch.setattr(F.ttnn, "deallocate", freed.append)
    build = SimpleNamespace(shared={})
    mk = lambda tag: SimpleNamespace(status=tag + "s", **{n: tag + n for n in F.OUTPUTS})  # noqa: E731
    f0, f1, f2 = mk("a"), mk("b"), mk("c")
    F.share_outputs(build, None)
    F.share_outputs(build, f0)
    F.share_outputs(build, f1)
    F.share_outputs(build, f2)
    assert freed == [f"{t}{n}" for t in "bc" for n in F.OUTPUTS]  # layers 1, 2 free their own
    assert all(getattr(f, n) == "a" + n for f in (f1, f2) for n in F.OUTPUTS)
    assert (f1.status, f2.status) == ("bs", "cs")  # the status record stays per layer

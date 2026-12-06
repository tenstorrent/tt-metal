# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_MF_DEAD_FOLD`` (CPU only, no device): the V2 dead rows (>= 2B) are routed inside moe_front by token 0's logits instead of a 0/1 fill matmul on the MoE input.
``env -u TT_VISIBLE_DEVICES python -m pytest --noconftest <this file>``."""

import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag as F
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_front as mf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_front import reference as ref

KDIR = Path(mf.__file__).resolve().parent / "kernels"


def test_front_opts_live_tokens_default_and_bounds():
    assert mf.FrontOpts().live_tokens == 32  # default = every token routes by its own row = today's front
    assert mf.FrontOpts(live_tokens=8).live_tokens == 8
    for bad in (0, -1, 33):
        with pytest.raises(ValueError, match="live_tokens"):  # allow-pytest.raises: run with --noconftest
            mf.FrontOpts(live_tokens=bad)


def test_set_live_tokens_replaces_the_frozen_opts():
    front = object.__new__(mf.MoeFront)
    front.opts = mf.FrontOpts()
    front.set_live_tokens(8)
    assert front.opts.live_tokens == 8 and dataclasses.replace(front.opts, live_tokens=32) == mf.FrontOpts()
    front.set_live_tokens(32)
    assert front.opts == mf.FrontOpts()


def test_kernel_reads_the_named_arg_and_flag_off_is_the_plain_row():
    src = (KDIR / "mf_worker_weights.cpp").read_text()
    assert 'get_named_compile_time_arg_val("live_tokens")' in src
    # the only use of the row: ONE select that folds to ``c`` when live_tokens >= tokens (flag off: the same code as before)
    assert re.search(r"src_row = \(live_tokens >= tokens \|\| c < live_tokens\) \? c : 0;", src)
    assert src.count("src_row") == 2  # the select and the top8_tiles call
    assert re.search(
        r"top8_tiles<slots>\(\s*reinterpret_cast<const volatile uint32_t\*>\(lg\.get_write_ptr\(\)\), lg_page / 4, src_row, ids, vals\);",
        src,
    )
    assert "mf_send(noc, src, 16, drain_x, drain_y, idx_l1 + c * 16)" in src  # the output slot stays c


@pytest.mark.parametrize("B", [1, 4, 8, 15])
def test_source_rows_equal_the_fill_matmul_on_the_logits(B):
    """token c of the fold reads logit row ``source_rows[c]``; the fill matmul copies row 0 into the rows >= 2B BEFORE the router: the same logit rows."""
    n = 2 * B
    rows = ref.token_source_rows(n)
    assert rows[:n] == list(range(n)) and rows[n:] == [0] * (32 - n)
    fill, _ = mtp_v2.dead_fill_matrices(B)
    g = torch.Generator().manual_seed(B)
    logits = torch.randn(32, 256, generator=g).bfloat16()
    assert torch.equal((fill.double() @ logits.double()).bfloat16(), logits[rows])  # exact 0/1 matmul
    idx, sc = ref.router_top8(logits)
    idx_f, sc_f = ref.router_top8(logits[rows])
    assert torch.equal(idx_f[n:], idx[:1].expand(32 - n, 8)) and torch.equal(sc_f[n:], sc[:1].expand(32 - n, 8))
    assert torch.equal(idx_f[:n], idx[:n]) and torch.equal(sc_f[:n], sc[:n])  # live rows untouched


def test_default_source_rows_are_the_identity():
    assert ref.token_source_rows(32) == list(range(32))


def test_active_experts_do_not_grow_with_the_dead_rows():
    """Dead rows that route like row 0 add no expert to the union; zero dead rows (no fill) add the zero row's own set."""
    g = torch.Generator().manual_seed(5)
    B = 4
    logits = torch.randn(32, 256, generator=g).bfloat16()
    logits[2 * B :] = 0  # the router logits of an all-zero row (zero x): a fixed set, here the lowest ids
    idx, _ = ref.router_top8(logits)
    live = set(idx[: 2 * B].flatten().tolist())
    assert len(set(idx.flatten().tolist())) > len(live)  # no fill: extra experts
    idx_f, _ = ref.router_top8(logits[ref.token_source_rows(2 * B)])
    assert set(idx_f.flatten().tolist()) == live  # fold: none


def test_flag_default_off_and_needs_the_front(monkeypatch):
    monkeypatch.delenv(F.ENV_DEAD_FOLD, raising=False)
    assert not F.dead_fold_enabled()
    monkeypatch.setenv(F.ENV_DEAD_FOLD, "1")
    monkeypatch.setenv(F.ENV, "1")
    assert F.dead_fold_enabled()
    monkeypatch.setenv(F.ENV, "0")  # the stock chain: no front, no fold
    assert not F.dead_fold_enabled()


def test_moe_block_set_dead_live_needs_the_fused_front():
    blk = object.__new__(mb.MoeBlock)
    blk.front, blk.use_front = None, False
    assert blk.set_dead_live(8) is False
    calls = []
    blk.front = SimpleNamespace(set_live_tokens=calls.append)
    blk.use_front = False  # the stock chain runs: the fill matmul must stay
    assert blk.set_dead_live(8) is False and calls == []
    blk.use_front = True
    assert blk.set_dead_live(8) is True and calls == [8]


class FakeLayer:
    def __init__(self, has_front=True):
        self.has_front, self.live = has_front, []

    def set_dead_live(self, n):
        self.live.append(n)
        return self.has_front


def _ctx(B=4, dead_rows="moe"):
    v2 = object.__new__(mtp_v2.V2Ctx)
    v2.B, v2.dead_rows, v2.fold = B, dead_rows, False
    v2.shift = SimpleNamespace(_mm=lambda m, x: ("matmul", m, x))
    v2.p_fill = "FILL"
    return v2


def test_fold_dead_is_off_by_default_and_fill_stays_a_matmul(monkeypatch):
    monkeypatch.delenv(F.ENV_DEAD_FOLD, raising=False)
    v2, layers = _ctx(), [FakeLayer(), FakeLayer()]
    assert v2.fold_dead(layers) is False and not v2.fold
    assert all(layer.live == [] for layer in layers)  # not even touched
    assert v2.fill_dead("blk") == ("matmul", "FILL", "blk")


@pytest.mark.parametrize("B", [4, 8])
def test_fold_dead_sets_2B_on_every_layer_and_fill_returns_the_block(monkeypatch, B):
    monkeypatch.setenv(F.ENV_DEAD_FOLD, "1")
    monkeypatch.setenv(F.ENV, "1")
    v2, layers = _ctx(B), [FakeLayer() for _ in range(3)]
    assert v2.fold_dead(layers) is True and v2.fold
    assert all(layer.live == [2 * B] for layer in layers)
    block = object()
    assert v2.fill_dead(block) is block  # the caller must not free it: ``moe_in is not block``


def test_fold_dead_is_all_or_nothing(monkeypatch):
    monkeypatch.setenv(F.ENV_DEAD_FOLD, "1")
    monkeypatch.setenv(F.ENV, "1")
    v2, layers = _ctx(), [FakeLayer(), FakeLayer(has_front=False), FakeLayer()]
    assert v2.fold_dead(layers) is False and not v2.fold
    assert layers[0].live == [8, 32]  # applied, then undone
    assert v2.fill_dead("blk") == ("matmul", "FILL", "blk")
    assert v2.fold_dead([object()]) is False  # an object without set_dead_live (e.g. a stub layer)


def test_fold_dead_needs_the_moe_mode(monkeypatch):
    monkeypatch.setenv(F.ENV_DEAD_FOLD, "1")
    monkeypatch.setenv(F.ENV, "1")
    for mode in ("off", "ple"):
        v2, layer = _ctx(dead_rows=mode), FakeLayer()
        assert v2.fold_dead([layer]) is False and layer.live == []

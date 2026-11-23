# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The one-user-per-chip attention's decode KV write from the head-transposed k / v (QWEN38_KV_WRITE_TRANSPOSED, on by
default: Qwen38SlotAttention._write_kv) against the old head slices on dim 2, on the torch stand-in of
tests/slot_attention_standin.py (the real decode step around the stand-in projections, RoPE and caches): outputs and
every cache row bitwise. On the device both paths move the same values (transpose and slices are data movement); the
Galaxy stage kv_write_stack4 compares them on the 4-layer stack and times the attention layer.
"""

import torch

from models.demos.qwen38_flash_next.tests import slot_attention_standin as st
from models.demos.qwen38_flash_next.tests.slot_attention_standin import COLS, DIM, Dist
from models.demos.qwen38_flash_next.tt.run_config import RunConfig

WIDTH = st.BUDGET // st.RATIO  # dense index rows


def _x_row(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-4, 5, (1, 1, COLS, DIM), generator=g).float() / 4
    return Dist(x[None].expand(COLS, *x.shape).clone())


def test_kv_write_transposed_equals_head_slices(monkeypatch):
    """Decode steps with kv_write_transposed on (the default) and off: outputs and every cache row bitwise."""
    tt = st.TorchTT()
    st.patch_modules(monkeypatch, tt)
    on, off = st.make_attention(4, kv_write_transposed=True), st.make_attention(4, kv_write_transposed=False)
    position = torch.tensor([0, 3, 7, 1])
    for step in range(5):
        active = torch.tensor([True, step % 2 == 0, True, step != 2])
        inputs = st.decode_step(on.indexer, position, active, WIDTH)
        x = _x_row(seed=40 + step)
        args = (inputs.cos, inputs.sin, inputs.rows, inputs.positions, inputs.active)
        a = on.forward_decode_slots(x, *args, qsa=inputs.qsa)
        b = off.forward_decode_slots(x, *args, qsa=inputs.qsa)
        assert torch.equal(a.data, b.data)
        position = torch.where(active, position + 1, position)
    for a, b in zip(on.kv_caches, off.kv_caches):
        assert torch.equal(a.k, b.k) and torch.equal(a.v, b.v)
        assert a.k.abs().sum() > 0


def test_kv_write_transposed_default_on():
    assert RunConfig().kv_write_transposed is True
    assert RunConfig.from_env({"QWEN38_KV_WRITE_TRANSPOSED": "0"}).kv_write_transposed is False

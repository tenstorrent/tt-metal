# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.bringup.tensor_view(base, shape, dtype, layout): a non-owning tensor over the prefix of base's DRAM buffer
(e.g. a 3072-row per-shape buffer aliasing the 5120-row one).

test_tensor_view_host: no device - the binding exists and refuses a base that is not an allocated device tensor (the
only check reachable without a device).
test_tensor_view_device: one chip (TENSOR_VIEW_DEVICE=1, else skipped) - TILE and ROW_MAJOR prefix views read base's
first rows, writes through a view land in base, deallocating a view leaves base intact, and every refusal (too large,
TILE dtype, ROW_MAJOR row bytes, layout, L1 base) raises with its message."""

import contextlib
import os
import re

import pytest
import torch
import ttnn


@contextlib.contextmanager
def refused(match):
    """The call raises with `match` in its message (runs with --noconftest: no expect_error fixture)."""
    try:
        yield
    except Exception as e:  # noqa: BLE001 (TT_FATAL surfaces as RuntimeError)
        assert re.search(match, str(e)), str(e)
        return
    raise AssertionError(f"not refused (expected {match!r})")


def _view():
    return getattr(ttnn.bringup, "tensor_view", None) or ttnn._ttnn.operations.bringup.tensor_view


def test_tensor_view_host():
    view = _view()
    assert "prefix alias" in view.__doc__
    host = ttnn.from_torch(
        torch.zeros(1, 1, 64, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    for shape in ([1, 1, 32, 64], ttnn.Shape([1, 1, 32, 64])):
        with refused("base must be an allocated device tensor"):
            view(host, shape, ttnn.bfloat16, ttnn.TILE_LAYOUT)


@pytest.mark.skipif(os.environ.get("TENSOR_VIEW_DEVICE") != "1", reason="device test: TENSOR_VIEW_DEVICE=1")
def test_tensor_view_device():
    view = _view()
    dev = ttnn.open_device(device_id=int(os.environ.get("TENSOR_VIEW_DEVICE_ID", "0")))
    try:
        dram = ttnn.DRAM_MEMORY_CONFIG
        for layout in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
            ref = torch.randn(1, 1, 160, 64).to(torch.bfloat16)
            base = ttnn.from_torch(ref, dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=dram)
            v = view(base, [1, 1, 96, 64], ttnn.bfloat16, layout)
            assert v.buffer_address() == base.buffer_address()
            assert torch.equal(ttnn.to_torch(v), ref[:, :, :96]), f"{layout}: view != base's first rows"
            new = torch.randn(1, 1, 96, 64).to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(new, dtype=ttnn.bfloat16, layout=layout), v)
            got = ttnn.to_torch(base)
            assert torch.equal(got[:, :, :96], new), f"{layout}: a write through the view is not in base"
            assert torch.equal(got[:, :, 96:], ref[:, :, 96:]), f"{layout}: a write through the view went past it"
            ttnn.deallocate(v)  # (non-owning: base keeps its memory)
            assert base.is_allocated() and torch.equal(ttnn.to_torch(base)[:, :, 96:], ref[:, :, 96:])
            with refused("the view takes"):
                view(base, [1, 1, 192, 64], ttnn.bfloat16, layout)
            other = ttnn.ROW_MAJOR_LAYOUT if layout == ttnn.TILE_LAYOUT else ttnn.TILE_LAYOUT
            with refused("layout"):
                view(base, [1, 1, 96, 64], ttnn.bfloat16, other)
            ttnn.deallocate(base)
        tb = ttnn.from_torch(torch.zeros(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        with refused("base's dtype"):
            view(tb, [1, 1, 32, 64], ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
        rb = ttnn.from_torch(torch.zeros(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        with refused("page is"):
            view(rb, [1, 1, 64, 32], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        lb = ttnn.from_torch(
            torch.zeros(1, 1, 64, 64),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        with refused("interleaved DRAM"):
            view(lb, [1, 1, 32, 64], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    finally:
        ttnn.close_device(dev)

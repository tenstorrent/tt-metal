# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime flat_rows of max_pool2d on a row-major input interleaved in L1: the regime pinned or picked on interleaved
calls, bit-exact against torch, the result's shards (the op's choice, or the scheme the caller names), a pool of its
own result, the session orders, and the calls the regime refuses.

1. calls on the whole part (CALLS), the first pool of YOLOv8l's SPPF block (256 channels at 20 x 20) among them;
2. a pool of the regime's own result, which must take the regime again, and the regime after another program and
   before tt-metal's to_memory_config and to_layout in one device session;
3. the NEO probe: every NEO's units come from that NEO;
4. calls the regime must refuse when pinned (ValueError naming the predicate) and leave to another split otherwise.
"""

import contextlib
import importlib

import pytest
import torch
import ttnn

import ttnn.operations.generated.max_pool2d.max_pool2d_program_artifacts as artifacts
from ttnn.operations.generated.max_pool2d import default_compute_kernel_config, max_pool2d
from ttnn.operations.generated.max_pool2d.axes import padding4, pooled_hw

# The module max_pool2d.py, which holds PINNED and plan_of_call: the package exports the function `max_pool2d` under
# the module's name, so the module is imported by its path.
op_module = importlib.import_module("ttnn.operations.generated.max_pool2d.max_pool2d")

FLAT = "fold-band+flat-rows"


@contextlib.contextmanager
def _pinned(split):
    """Every call made inside runs the split `split` names; None: the op's own pick."""
    op_module.PINNED = split
    try:
        yield
    finally:
        op_module.PINNED = None


def _reference(x, n, h, w, c, kernel_size, stride, padding, dilation, ceil_mode=False):
    """The pooled images in float64, as [1, 1, N*H_out*W_out, C]: torch's max pooling of the images as [N, C, H, W],
    extended with minus infinity by the padding and by whatever `ceil_mode` adds below and to the right (torch itself
    takes one padding for both sides)."""
    images = x.double().reshape(n, h, w, c).permute(0, 3, 1, 2)
    top, bottom, left, right = padding4(padding)
    out_h, out_w = pooled_hw(h, w, kernel_size, stride, padding, dilation, ceil_mode)
    # Every window of the output must fit: the last may reach beyond the padding the caller gave.
    below = max(bottom, (out_h - 1) * stride[0] + dilation[0] * (kernel_size[0] - 1) + 1 - h - top)
    beside = max(right, (out_w - 1) * stride[1] + dilation[1] * (kernel_size[1] - 1) + 1 - w - left)
    extended = torch.nn.functional.pad(images, (left, beside, top, below), value=float("-inf"))
    pooled = torch.nn.functional.max_pool2d(
        extended, tuple(kernel_size), stride=tuple(stride), dilation=tuple(dilation)
    )[:, :, :out_h, :out_w]
    return pooled.permute(0, 2, 3, 1).reshape(1, 1, n * out_h * out_w, c)


def _busiest_pieces(plan):
    """Stick pieces the busiest reader thread of a plan stages from an interleaved input."""
    return max(max(n for n, _ in artifacts.flat_stage_pieces(plan, cp)) for cp in plan.cores if cp.num_positions)


def _clusters(device):
    grid = device.compute_with_storage_grid_size()
    return grid.x * grid.y


SCHEMES = {
    None: None,
    "height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}
POOL5 = ((5, 5), (1, 1), (2, 2))
ASYM_1_2 = ((5, 5), (1, 1), (2, 2, 1, 2))
ASYM_2_1 = ((5, 5), (1, 1), (2, 2, 2, 1))

# name: (n, h, w, c, kernel, stride, padding, distribution, applied_shard_scheme, fp32_dest_acc_en, pinned,
#        the result's sharding, its shard shape, its shards).
# pinned: the split is pinned (the op's own pick is another).
CALLS = {
    "sppf_normal": (1, 20, 20, 256, *POOL5, "normal", None, True, False, "block", [100, 32], 32),
    "sppf_negative": (1, 20, 20, 256, *POOL5, "negative", None, True, False, "block", [100, 32], 32),
    "c64": (1, 20, 20, 64, *POOL5, "negative", None, True, False, "block", [100, 32], 8),
    "c32": (1, 20, 20, 32, *POOL5, "negative", None, True, False, "height", [20, 32], 20),
    "c512_width": (1, 8, 8, 512, *POOL5, "negative", None, True, False, "width", [64, 32], 16),
    "w13_3x3": (1, 12, 13, 64, (3, 3), (1, 1), (1, 1), "negative", None, True, False, "block", [39, 32], 8),
    "asym_left1_right2": (1, 16, 16, 64, *ASYM_1_2, "negative", None, True, False, "block", [60, 32], 8),
    "asym_left2_right1": (1, 16, 16, 64, *ASYM_2_1, "negative", None, True, False, "block", [60, 32], 8),
    "k7": (1, 8, 14, 64, (7, 7), (1, 1), (3, 3), "negative", None, True, False, "block", [28, 32], 8),
    "batch_2": (2, 8, 8, 64, *POOL5, "negative", None, True, False, "block", [32, 32], 8),
    "many_units": (1, 24, 20, 64, *POOL5, "normal", None, True, False, "block", [120, 32], 8),
    "no_pad_3x3": (1, 10, 10, 64, (3, 3), (1, 1), (0, 0), "negative", None, True, False, "block", [16, 32], 8),
    "window_2x3": (1, 8, 12, 64, (2, 3), (1, 1), (1, 1), "negative", None, True, True, "block", [36, 32], 6),
    "dest16": (1, 20, 20, 64, *POOL5, "negative", None, False, False, "block", [100, 32], 8),
    "scheme_block": (1, 20, 20, 256, *POOL5, "negative", "block", True, False, "block", [100, 32], 32),
    "scheme_width": (1, 8, 8, 64, *POOL5, "normal", "width", True, False, "width", [64, 32], 2),
    "scheme_height_c32": (1, 8, 8, 32, *POOL5, "negative", "height", True, False, "height", [8, 32], 8),
}


def _input(device, name, seed=0):
    n, h, w, c = CALLS[name][:4]
    dist = CALLS[name][7]
    torch.manual_seed(seed)
    shape = (1, 1, n * h * w, c)
    x = (-torch.rand(shape) if dist == "negative" else torch.randn(shape)).to(torch.bfloat16)
    return x, ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )


def _check(got, want, name):
    got = got.to(torch.float64).reshape(want.shape)
    bad = (got != want).nonzero()
    assert bad.numel() == 0, f"{name}: {bad.shape[0]} elements differ, first at {bad[:4].tolist()}"


def _kwargs(name):
    scheme, fp32 = CALLS[name][8:10]
    kwargs = {}
    if scheme is not None:
        kwargs["applied_shard_scheme"] = SCHEMES[scheme]
    if not fp32:
        kwargs["compute_kernel_config"] = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
        )
    return kwargs


def _pool(name, xt, pinned=None, want=FLAT, **kwargs):
    """The call `name` on tensor xt with the regime's split `want` (pinned where the entry says), and the plan it
    ran."""
    n, h, w, c, k, s, p = CALLS[name][:7]
    pinned = CALLS[name][10] if pinned is None else pinned
    with _pinned(want if pinned else None):
        plan = op_module.plan_of_call(xt, n, h, w, c, k, s, p, (1, 1), **kwargs)
        assert artifacts.split_name(plan) == want, f"{name} runs {artifacts.split_name(plan)}"
        return max_pool2d(xt, n, h, w, c, k, s, p, (1, 1), **kwargs), plan


@pytest.mark.parametrize("name", list(CALLS))
def test_call_exact(device, name):
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    n, h, w, c, k, s, p = CALLS[name][:7]
    sharding, shard, shards = CALLS[name][11:14]
    x, xt = _input(device, name)
    out, plan = _pool(name, xt, **_kwargs(name))
    _check(ttnn.to_torch(out), _reference(x, n, h, w, c, k, s, p, (1, 1)), name)
    # The result is sharded in L1 (the op's choice of scheme, or the caller's), a tile of channels and whole output
    # rows a shard.
    config = out.memory_config()
    assert config.buffer_type == ttnn.BufferType.L1 and config.memory_layout == SCHEMES[sharding], config
    assert list(config.shard_spec.shape) == shard and config.shard_spec.grid.num_cores() == shards, config
    assert plan.flat_banks == 32 and _busiest_pieces(plan) > 0
    # On the part's 32 banks the pages are walked in page order by FLAT_READERS_PAGE_ORDER threads.
    readers = artifacts.FLAT_READERS_PAGE_ORDER
    assert artifacts.flat_page_order(plan.flat_banks) is True and plan.flat_lay.readers == readers, plan.flat_lay
    if name.startswith("sppf_"):  # 180 pieces a cluster (9 band rows of 20), thread k the pages k, k + R, ...
        assert _busiest_pieces(plan) == -(-180 // readers), _busiest_pieces(plan)


def test_page_order_rule():
    """The interleaved stage-in walks the pages in page order where the L1 banks outnumber the threads a
    data-movement kernel may have, with threads of its own; else (the 2 banks of a two-cluster device, where page
    order is the slower) in runs of one bank; a sharded input (no banks) has neither."""
    assert artifacts.flat_page_order(32) and not artifacts.flat_page_order(2) and not artifacts.flat_page_order(0)
    assert not artifacts.flat_page_order(artifacts.FREE_DM_HARTS)
    assert artifacts.flat_page_order(artifacts.FREE_DM_HARTS + 1)
    assert artifacts.flat_readers(0) == artifacts.FLAT_READERS
    assert artifacts.flat_readers(2) == artifacts.FLAT_READERS_INTERLEAVED
    assert artifacts.flat_readers(32) == artifacts.FLAT_READERS_PAGE_ORDER <= artifacts.FREE_DM_HARTS


def test_pool_of_result_and_session_order(device):
    """The second pool takes the regime on the first's result (the op's own pick), and the session order: another
    program first (tt-metal's own, and another split of this op), the regime twice, then tt-metal's to_memory_config
    on its result; and tt-metal's to_layout straight on a result of whole tiles, the regime after it."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    name = "sppf_negative"
    n, h, w, c, k, s, p = CALLS[name][:7]
    x, xt = _input(device, name)
    want1 = _reference(x, n, h, w, c, k, s, p, (1, 1))
    want2 = _reference(want1.to(torch.bfloat16), n, h, w, c, k, s, p, (1, 1))
    ttnn.to_torch(ttnn.to_memory_config(xt, ttnn.DRAM_MEMORY_CONFIG))  # a tt-metal program first
    with _pinned("fold-band+column-tiles"):  # and another split of the op
        _check(ttnn.to_torch(max_pool2d(xt, n, h, w, c, k, s, p, (1, 1))), want1, name + " column-tiles")
    out1, _ = _pool(name, xt)
    # A pool of the regime's own result, the op's pick: its rows are resident in the first pool's block shards, with a
    # halo in the neighbours', so NEO 0 stages them (regime neo_staged_band).
    out2, plan2 = _pool(name, out1, pinned=False, want=FLAT + "+neo-staged-band")
    assert plan2.flat_banks == 0 and artifacts.neo_staged(plan2)
    moved = ttnn.to_memory_config(out2, ttnn.L1_MEMORY_CONFIG)  # a tt-metal program on the result, before any read
    _check(ttnn.to_torch(out1), want1, name)
    _check(ttnn.to_torch(out2), want2, name + " pooled again")
    _check(ttnn.to_torch(moved), want2, name + " to_memory_config")
    out3, _ = _pool(name, xt)
    _check(ttnn.to_torch(out3), want1, name + " again")  # the regime again after tt-metal's programs
    # A result whose shards are whole tiles (two width shards of 64 sticks): tt-metal's to_layout straight on it,
    # before anything is read, then the regime again; and a pool of that result.
    name = "scheme_width"
    n, h, w, c, k, s, p = CALLS[name][:7]
    x, xt = _input(device, name)
    want = _reference(x, n, h, w, c, k, s, p, (1, 1))
    out, _ = _pool(name, xt, **_kwargs(name))
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(tiled), want, name + " to_layout")
    out, _ = _pool(name, xt, **_kwargs(name))
    _check(ttnn.to_torch(out), want, name + " after to_layout")
    # A pool of that result, the op's pick: two width shards hold every row (no halo), so NEO 0 stages them all.
    again, plan = _pool(name, out, pinned=False, want=FLAT + "+neo-staged-band")
    want_again = _reference(want.to(torch.bfloat16), n, h, w, c, k, s, p, (1, 1))
    _check(ttnn.to_torch(again), want_again, name + " pooled again")


def test_every_neo_packs_its_own(device):
    """The NEO probe: with NEO t's bit of neo_mask clear NEO t's packer packs none of its units into the result, so
    exactly the sticks of NEO t's units keep the sentinel of a preallocated result."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    name = "sppf_normal"
    n, h, w, c, k, s, p = CALLS[name][:7]
    x, xt = _input(device, name)
    want = _reference(x, n, h, w, c, k, s, p, (1, 1)).reshape(n * h * w, c)
    geo = op_module.geometry(n, h, w, c, k, s, p, (1, 1))
    config = default_compute_kernel_config()
    plan = op_module.plan_of(xt, geo, config)
    assert plan.flat and plan.flat_banks
    lay = plan.flat_lay
    rows = int(plan.output_memory.shard_spec.shape[0]) // w  # output rows a cluster
    sentinel = 12288.0  # exact in bfloat16
    for t in range(4):
        filled = ttnn.from_torch(
            torch.full((1, 1, n * h * w, c), sentinel).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=plan.output_memory,
        )
        out = op_module._dispatch(xt, geo, config, output=filled, neo_mask=0xF & ~(1 << t))
        got = ttnn.to_torch(out).to(torch.float64).reshape(n * h * w, c)
        for row in range(n * h * w):
            i, j = divmod(row, w)
            unit = ((i % rows) * lay.pitch + j) // lay.unit
            if unit == t:
                assert (got[row] == sentinel).all(), f"NEO {t}: stick {row} was written"
            else:
                assert (got[row] == want[row]).all(), f"NEO {t} masked: stick {row} differs"


# name: (n, h, w, c, kernel, stride, padding, dilation, layout, buffer, dtype, keyword arguments)
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
HEIGHT_SCHEME = {"applied_shard_scheme": ttnn.TensorMemoryLayout.HEIGHT_SHARDED}
WIDTH_SCHEME = {"applied_shard_scheme": ttnn.TensorMemoryLayout.WIDTH_SHARDED}
REFUSED = {
    "stride_2": (1, 16, 16, 64, (3, 3), (2, 2), (1, 1), (1, 1), RM, "L1", ttnn.bfloat16, {}),
    "dilation_2": (1, 16, 16, 64, (5, 5), (1, 1), (2, 2), (2, 2), RM, "L1", ttnn.bfloat16, {}),
    "c48": (1, 16, 16, 48, *POOL5, (1, 1), RM, "L1", ttnn.bfloat16, {}),
    "groups_above_grid": (1, 4, 4, 33 * 32, *POOL5, (1, 1), RM, "L1", ttnn.bfloat16, {}),
    "tile_layout": (1, 16, 16, 64, *POOL5, (1, 1), TILE, "L1", ttnn.bfloat16, {}),
    "dram": (1, 16, 16, 64, *POOL5, (1, 1), RM, "DRAM", ttnn.bfloat16, {}),
    "float32": (1, 16, 16, 64, *POOL5, (1, 1), RM, "L1", ttnn.float32, {"dtype": ttnn.float32}),
    "float32_result": (1, 16, 16, 64, *POOL5, (1, 1), RM, "L1", ttnn.bfloat16, {"dtype": ttnn.float32}),
    "named_result": (1, 16, 16, 64, *POOL5, (1, 1), RM, "L1", ttnn.bfloat16, {"memory_config": ttnn.L1_MEMORY_CONFIG}),
    "height_scheme_c64": (1, 16, 16, 64, *POOL5, (1, 1), RM, "L1", ttnn.bfloat16, HEIGHT_SCHEME),
    "width_scheme_batch": (2, 8, 8, 64, *POOL5, (1, 1), RM, "L1", ttnn.bfloat16, WIDTH_SCHEME),
}
# Calls the regime takes when pinned and the op's own pick leaves to another split (no fewer operand tiles).
NOT_PICKED = {
    "window_1x3": (1, 8, 12, 64, (1, 3), (1, 1), (0, 1), (1, 1), RM, "L1", ttnn.bfloat16, {}),
}


def _refused_input(device, entry):
    n, h, w, c = entry[:4]
    layout, buffer, dtype = entry[8:11]
    torch.manual_seed(0)
    x = (-torch.rand((1, 1, n * h * w, c))).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    memory = ttnn.L1_MEMORY_CONFIG if buffer == "L1" else ttnn.DRAM_MEMORY_CONFIG
    return x, ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory)


@pytest.mark.parametrize("name", list(REFUSED) + list(NOT_PICKED))
def test_refused(device, expect_error, name):
    """A call outside the predicate: the pinned split raises ValueError naming the predicate; a call inside it that
    the selection leaves alone runs another split. Either way the op's own pick is exact as before."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    entry = REFUSED.get(name) or NOT_PICKED[name]
    n, h, w, c, k, s, p, d = entry[:8]
    kwargs = entry[11]
    x, xt = _refused_input(device, entry)
    if name in REFUSED:
        with expect_error(ValueError, "flat-rows needs"):
            op_module.plan_of_call(xt, n, h, w, c, k, s, p, d, split=FLAT, **kwargs)
    else:
        pinned = op_module.plan_of_call(xt, n, h, w, c, k, s, p, d, split=FLAT, **kwargs)
        assert artifacts.split_name(pinned) == FLAT
    plan = op_module.plan_of_call(xt, n, h, w, c, k, s, p, d, **kwargs)
    assert "flat-rows" not in artifacts.split_name(plan), artifacts.split_name(plan)
    want = _reference(x, n, h, w, c, k, s, p, d)
    if kwargs.get("dtype", ttnn.bfloat16) == ttnn.bfloat16:
        want = want.to(torch.bfloat16).to(torch.float64)  # a float32 maximum is rounded once, to the nearest bfloat16
    _check(ttnn.to_torch(max_pool2d(xt, n, h, w, c, k, s, p, d, **kwargs)), want, name)

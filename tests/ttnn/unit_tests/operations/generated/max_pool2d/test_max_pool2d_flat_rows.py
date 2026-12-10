# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime flat_rows of max_pool2d on a sharded row-major input (a padded row-major band per cluster, kh strided
unpacks a unit, the fold along the tile's rows in DEST and the unit's row segments packed straight into the result
shard), and regime neo_staged_band layered on it (NEO 0 stages the band rows resident on the cluster, the reader the
halo only, and the NEOs pre-fold), each bit-exact against torch:

1. calls on the whole part (CALLS): the second and third pool of YOLOv8l's SPPF block (256 channels at 20 x 20,
   block-sharded) with all-negative inputs (a padded position must never win) and with values of both signs, the
   width-sharded 8 x 8 pool of YOLOv8's op tests, height shards of whole rows, W not a multiple of 4 with a 3x3 window,
   a 7x7 window whose halo spans two neighbour shards, one shard on one core, no padding, asymmetric padding, a batch,
   several units a NEO, a 16-bit DEST, and every window width's fold along the rows (kw 1 to 32);
2. a pool of the regime's own result, and the regime after another program and before tt-metal's to_layout in one
   device session; each NEO's sticks are its own (the neo_mask probe);
3. calls the regime must refuse when pinned (ValueError naming the predicate) and leave to another split otherwise;
4. the two stage-ins: every call of NEO_CALLS runs split fold-band+flat-rows+neo-staged-band (the op's own pick where
   the entry is not pinned) and, pinned to fold-band+flat-rows, the reader's stage-in of every row; a call with a
   shard under a tile of sticks refuses neo-staged-band when pinned to it.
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
NEO = FLAT + "+neo-staged-band"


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


def _clusters(device):
    grid = device.compute_with_storage_grid_size()
    return grid.x * grid.y


def _mem(kind, n, h, w, c, device, shards):
    rows = n * h * w
    grid = device.compute_with_storage_grid_size()
    if kind in ("height", "width"):
        cores = ttnn.num_cores_to_corerangeset(shards, grid, row_wise=True)
        shape = [rows // shards, c] if kind == "height" else [rows, c // shards]
        return ttnn.create_sharded_memory_config(
            shape=shape,
            core_grid=cores,
            strategy=ttnn.ShardStrategy.HEIGHT if kind == "height" else ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
    across, down = shards  # block: channel groups across, row shards down
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
    return ttnn.create_sharded_memory_config(
        shape=[rows // down, c // across],
        core_grid=cores,
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


# name: (n, h, w, c, kernel, stride, padding, dilation, memory, shards, distribution, pinned, fp32_dest_acc_en)
# pinned: the split is pinned (a height shard with idle clusters is shard-spread's by the op's own pick).
CALLS = {
    "sppf_blocks_negative": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), (1, 1), "block", (8, 4), "negative", False, True),
    "sppf_blocks_normal": (1, 20, 20, 256, (5, 5), (1, 1), (2, 2), (1, 1), "block", (8, 4), "normal", False, True),
    "width_8x8x64": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), (1, 1), "width", 2, "normal", False, True),
    "width_8x8x64_negative": (1, 8, 8, 64, (5, 5), (1, 1), (2, 2), (1, 1), "width", 2, "negative", False, True),
    "height_32_rows": (1, 32, 8, 32, (5, 5), (1, 1), (2, 2), (1, 1), "height", 32, "normal", False, True),
    "height_4x3rows": (1, 12, 16, 32, (5, 5), (1, 1), (2, 2), (1, 1), "height", 4, "negative", True, True),
    "blocks_w13_3x3": (1, 12, 13, 64, (3, 3), (1, 1), (1, 1), (1, 1), "block", (2, 4), "negative", False, True),
    "blocks_7x7": (1, 8, 14, 64, (7, 7), (1, 1), (3, 3), (1, 1), "block", (2, 4), "negative", False, True),
    "one_shard_height": (1, 8, 8, 32, (5, 5), (1, 1), (2, 2), (1, 1), "height", 1, "negative", True, True),
    "one_shard_width": (1, 8, 8, 32, (5, 5), (1, 1), (2, 2), (1, 1), "width", 1, "normal", True, True),
    "no_pad_3x3": (1, 8, 8, 32, (3, 3), (1, 1), (0, 0), (1, 1), "height", 1, "negative", True, True),
    "asym_left1_right2": (1, 16, 16, 32, (5, 5), (1, 1), (2, 2, 1, 2), (1, 1), "height", 4, "negative", True, True),
    "asym_left2_right1": (1, 16, 16, 32, (5, 5), (1, 1), (2, 2, 2, 1), (1, 1), "height", 4, "negative", True, True),
    "batch_2": (2, 8, 8, 32, (5, 5), (1, 1), (2, 2), (1, 1), "height", 4, "negative", True, True),
    "many_units": (1, 24, 20, 32, (5, 5), (1, 1), (2, 2), (1, 1), "height", 1, "normal", True, True),
    "dest16": (1, 20, 20, 64, (5, 5), (1, 1), (2, 2), (1, 1), "block", (2, 4), "negative", False, False),
    "window_2x3": (1, 8, 12, 32, (2, 3), (1, 1), (1, 1), (1, 1), "height", 1, "negative", True, True),
    # The H pass in DEST (kernels/h_in_dest.h): every block body (a window of 2, 3, 4, 5 rows), passes composed
    # (6..32), a window of one column (no H pass), a 16-bit DEST for each body
    "kw2": (1, 8, 12, 32, (3, 2), (1, 1), (1, 1), (1, 1), "height", 1, "normal", True, True),
    "kw4": (1, 8, 12, 32, (3, 4), (1, 1), (1, 1), (1, 1), "height", 1, "normal", True, True),
    "kw6": (1, 8, 12, 32, (3, 6), (1, 1), (1, 2), (1, 1), "height", 1, "negative", True, True),
    "kw8": (1, 8, 20, 32, (2, 8), (1, 1), (1, 3), (1, 1), "height", 1, "normal", True, True),
    "kw9": (1, 8, 20, 32, (3, 9), (1, 1), (1, 4), (1, 1), "height", 1, "negative", True, True),
    "kw13": (1, 8, 20, 32, (3, 13), (1, 1), (1, 6), (1, 1), "height", 1, "normal", True, True),
    "kw17": (1, 6, 24, 32, (3, 17), (1, 1), (1, 8), (1, 1), "height", 1, "negative", True, True),
    "kh1_kw20": (1, 6, 24, 32, (1, 20), (1, 1), (0, 9), (1, 1), "height", 1, "normal", True, True),
    "kh1_kw32": (1, 2, 34, 32, (1, 32), (1, 1), (0, 16), (1, 1), "height", 1, "negative", True, True),
    "kw1": (1, 8, 12, 32, (3, 1), (1, 1), (1, 0), (1, 1), "height", 1, "normal", True, True),
    "dest16_kw2": (1, 8, 12, 32, (3, 2), (1, 1), (1, 1), (1, 1), "height", 1, "negative", True, False),
    "dest16_kw3": (1, 8, 12, 32, (2, 3), (1, 1), (1, 1), (1, 1), "height", 1, "normal", True, False),
    "dest16_kw4": (1, 8, 12, 32, (3, 4), (1, 1), (1, 1), (1, 1), "height", 1, "normal", True, False),
    "dest16_7x7": (1, 8, 14, 64, (7, 7), (1, 1), (3, 3), (1, 1), "block", (2, 4), "normal", False, False),
    # neo_staged_band: rows wider than a tile (two staged tiles a row) and several units a NEO
    "units_40x40": (1, 40, 40, 64, (5, 5), (1, 1), (2, 2), (1, 1), "block", (2, 4), "normal", True, True),
    "wide_rows_3x3": (1, 8, 40, 32, (3, 3), (1, 1), (1, 1), (1, 1), "height", 4, "negative", True, True),
}
# The calls regime neo_staged_band takes: a shard of at least 32 sticks, at most FLAT_NEO_STAGE_TILES resident tiles a
# cluster; with no halo row (width shards, one shard) NEO 0 stages every band row. The others keep the reader's
# stage-in (split FLAT): a shard under a tile of sticks (height_32_rows: 8, blocks_7x7 and dest16_7x7: 28).
NEO_CALLS = {
    "width_8x8x64",
    "width_8x8x64_negative",
    "one_shard_height",
    "one_shard_width",
    "sppf_blocks_negative",
    "sppf_blocks_normal",
    "height_4x3rows",
    "blocks_w13_3x3",
    "asym_left1_right2",
    "asym_left2_right1",
    "batch_2",
    "dest16",
    "units_40x40",
    "wide_rows_3x3",
}


def _input(device, name, seed=0):
    n, h, w, c, _, _, _, _, kind, shards, dist = CALLS[name][:11]
    torch.manual_seed(seed)
    shape = (1, 1, n * h * w, c)
    x = (-torch.rand(shape) if dist == "negative" else torch.randn(shape)).to(torch.bfloat16)
    mem = _mem(kind, n, h, w, c, device, shards)
    return x, ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem)


def _check(got, want, name):
    got = got.to(torch.float64).reshape(want.shape)
    bad = (got != want).nonzero()
    assert bad.numel() == 0, f"{name}: {bad.shape[0]} elements differ, first at {bad[:4].tolist()}"


def _pool(name, xt, split=None, **kwargs):
    """The call `name` on tensor xt with the regime's split and the plan it ran: the split the call takes (NEO for the
    calls of NEO_CALLS, else FLAT), pinned where the entry says and the op's own pick otherwise; or `split`, pinned."""
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    pinned, fp32 = CALLS[name][11:13]
    if not fp32:
        kwargs["compute_kernel_config"] = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
        )
    want = split or (NEO if name in NEO_CALLS else FLAT)
    with _pinned(want if pinned or split else None):
        plan = op_module.plan_of_call(xt, n, h, w, c, k, s, p, d, **kwargs)
        assert artifacts.split_name(plan) == want, f"{name} runs {artifacts.split_name(plan)}"
        return max_pool2d(xt, n, h, w, c, k, s, p, d, **kwargs), plan


@pytest.mark.parametrize("name", list(CALLS))
def test_call_exact(device, name):
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    x, xt = _input(device, name)
    out, plan = _pool(name, xt)
    _check(ttnn.to_torch(out), _reference(x, n, h, w, c, k, s, p, d), name)
    # The result is sharded like the input, on the input's cores.
    assert out.memory_config().memory_layout == xt.memory_config().memory_layout
    assert out.memory_config().shard_spec.grid == xt.memory_config().shard_spec.grid


@pytest.mark.parametrize("name", sorted(NEO_CALLS))
def test_call_exact_reader_staged(device, name):
    """The regime flat_rows keeps the calls neo_staged_band takes: pinned to it, the reader stages every band row."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    x, xt = _input(device, name)
    out, plan = _pool(name, xt, split=FLAT)
    assert not artifacts.neo_staged(plan)
    _check(ttnn.to_torch(out), _reference(x, n, h, w, c, k, s, p, d), name)


@pytest.mark.parametrize("name", ["height_32_rows", "blocks_7x7"])
def test_neo_staged_refused_when_pinned(device, expect_error, name):
    """neo_staged_band's predicate: a shard under a tile of sticks, and the pinned split raises ValueError naming it;
    the op's own pick is flat_rows with the reader's stage-in."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    x, xt = _input(device, name)
    with expect_error(ValueError, "neo-staged-band needs"):
        op_module.plan_of_call(xt, n, h, w, c, k, s, p, d, split=NEO)


def test_pool_of_result_and_session_order(device):
    """The regime takes its own result, and the session order: another program first (tt-metal's own, and another
    split of this op), the regime twice, then tt-metal's to_layout and to_memory_config on its result."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    name = "sppf_blocks_negative"
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    x, xt = _input(device, name)
    want1 = _reference(x, n, h, w, c, k, s, p, d)
    want2 = _reference(want1.to(torch.bfloat16), n, h, w, c, k, s, p, d)
    ttnn.to_torch(ttnn.to_memory_config(xt, ttnn.L1_MEMORY_CONFIG))  # a tt-metal program first
    with _pinned("fold-band"):  # and another split of the op
        _check(ttnn.to_torch(max_pool2d(xt, n, h, w, c, k, s, p, d)), want1, name + " fold-band")
    out1, _ = _pool(name, xt)
    out2, _ = _pool(name, out1)  # a pool of the regime's own result
    # A tt-metal program on the result, before anything is read. (tt-metal's to_layout of this interleaved copy to
    # tiles hangs on the simulator, after split fold-band too: it is not made here.)
    moved = ttnn.to_memory_config(out2, ttnn.L1_MEMORY_CONFIG)
    _check(ttnn.to_torch(out1), want1, name)
    _check(ttnn.to_torch(out2), want2, name + " pooled again")
    _check(ttnn.to_torch(moved), want2, name + " to_memory_config")
    out3, _ = _pool(name, xt)
    _check(ttnn.to_torch(out3), want1, name + " again")  # the regime again after tt-metal's programs
    # A result whose shard is whole tiles (one shard of 64 sticks): tt-metal's to_layout straight on it, before
    # anything is read, then the regime again.
    name = "one_shard_height"
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    x, xt = _input(device, name)
    want = _reference(x, n, h, w, c, k, s, p, d)
    out, _ = _pool(name, xt)
    tiled = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    _check(ttnn.to_torch(tiled), want, name + " to_layout")
    out, _ = _pool(name, xt)
    _check(ttnn.to_torch(out), want, name + " after to_layout")


def test_every_neo_packs_its_own(device):
    """The NEO probe: with NEO t's bit of neo_mask clear NEO t's packer packs none of its units into the result, so
    exactly the sticks of NEO t's units keep the sentinel of a preallocated result."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    name = "sppf_blocks_normal"
    n, h, w, c, k, s, p, d = CALLS[name][:8]
    x, xt = _input(device, name)
    want = _reference(x, n, h, w, c, k, s, p, d).reshape(n * h * w, c)
    geo = op_module.geometry(n, h, w, c, k, s, p, d)
    config = default_compute_kernel_config()
    plan = op_module.plan_of(xt, geo, config)
    assert plan.flat
    lay = plan.flat_lay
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
        rows = 5  # output rows a cluster (a shard of 100 sticks)
        for row in range(n * h * w):
            i, j = divmod(row, w)
            unit = ((i % rows) * lay.pitch + j) // lay.unit
            if unit == t:
                assert (got[row] == sentinel).all(), f"NEO {t}: stick {row} was written"
            else:
                assert (got[row] == want[row]).all(), f"NEO {t} masked: stick {row} differs"


REFUSED = {
    # stride 2
    "stride_2": (1, 16, 16, 32, (3, 3), (2, 2), (1, 1), (1, 1), "height", 4),
    # dilation 2
    "dilation_2": (1, 16, 16, 32, (5, 5), (1, 1), (2, 2), (2, 2), "height", 4),
    # 64 channels a core
    "two_tiles": (1, 16, 16, 64, (5, 5), (1, 1), (2, 2), (1, 1), "height", 4),
    # 16 channels a core
    "half_tile": (1, 16, 16, 16, (5, 5), (1, 1), (2, 2), (1, 1), "height", 4),
    # output rows that are not whole rows of a shard (H_out != H)
    "ragged_rows": (1, 16, 16, 32, (5, 5), (1, 1), (0, 2, 2, 1), (1, 1), "height", 4),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_refused_when_pinned(device, expect_error, name):
    """A call outside the predicate: the pinned split raises ValueError naming the predicate, and the op's own pick is
    a split without the regime, exact as before."""
    if _clusters(device) != 32:
        pytest.skip("made on the whole part")
    n, h, w, c, k, s, p, d, kind, shards = REFUSED[name]
    torch.manual_seed(0)
    x = (-torch.rand((1, 1, n * h * w, c))).to(torch.bfloat16)
    xt = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_mem(kind, n, h, w, c, device, shards),
    )
    with expect_error(ValueError, "flat-rows needs"):
        op_module.plan_of_call(xt, n, h, w, c, k, s, p, d, split=FLAT)
    plan = op_module.plan_of_call(xt, n, h, w, c, k, s, p, d)
    assert "flat-rows" not in artifacts.split_name(plan)
    _check(ttnn.to_torch(max_pool2d(xt, n, h, w, c, k, s, p, d)), _reference(x, n, h, w, c, k, s, p, d), name)

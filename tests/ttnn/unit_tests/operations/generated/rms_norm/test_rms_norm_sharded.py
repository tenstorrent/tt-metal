# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The sharded regime of rms_norm: width-sharded inputs, then block-sharded ones and the in-place form.

  * values: width-sharded L1 inputs on 1 to 32 cores, rectangular and not, one tile-row and many (the combine's
    lookahead), both DEST widths; the result sharded exactly as the input is;
  * structure: the program reads no shard through a TensorAccessor (x and out rings borrowed from the shards, no
    tensor binding of x or out), and the combine kernel is bound on every core of the shard grid;
  * the program config and memory config the models pass, and the refusal of ones that do not describe the input;
  * one device session: the sharded program after other programs and before a tt-metal program.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    assert_close,
    program_config_for,
    reference,
    sharded_memory_config,
)


def _width_config(device, shape, cores=None):
    """A width-sharded L1 config over as many cores as divide the width evenly, or one on exactly `cores` cores."""
    if cores is None:
        return sharded_memory_config("width", tuple(shape), ttnn.TILE_LAYOUT, device)
    grid = device.compute_with_storage_grid_size()
    rows = -(-shape[-2] // 32) * 32 * (shape[0] * shape[1] if len(shape) == 4 else 1)
    width = -(-shape[-1] // 32) * 32
    return ttnn.create_sharded_memory_config(
        shape=(rows, width // cores),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _inputs(device, shape, seed=0, cores=None):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, -(-shape[-1] // 32), 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        tx,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_width_config(device, shape, cores),
    )
    g = ttnn.from_torch(
        tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return tx, tg, x, g


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2 if fp32 else ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=fp32,
        math_approx_mode=not fp32,
    )


def _run(device, shape, *, eps=1e-5, fp32=False, seed=0, cores=None, **kwargs):
    tx, tg, x, g = _inputs(device, shape, seed, cores)
    out = rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32), **kwargs)
    assert out.memory_config() == x.memory_config()  # sharded exactly as the input
    assert_close(ttnn.to_torch(out), reference(tx, eps, weight=tg))
    return out


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,cores",
    [
        ((1, 1, 32, 256), 1),  # a group of one: the combiner sends to itself
        ((1, 1, 32, 256), 4),  # 4 cores, 2 tiles each
        ((1, 1, 32, 160), None),  # 5 cores: an odd group (the gather slot's zero pad tile)
        ((1, 1, 32, 2048), None),  # Llama's call: 32 cores, 2 tiles each
        ((1, 1, 32, 2560), None),  # Qwen's call: 20 cores (8 + 8 + 4, not a rectangle), 4 tiles each
        ((1, 1, 64, 2048), None),  # 2 tile-rows: the lookahead
        ((1, 1, 17, 64), None),  # padded rows (h non-aligned)
        ((4, 8, 32, 256), None),  # 32 tile-rows on 8 cores: lookahead over many rows
    ],
    ids=["1core", "4cores", "5cores_odd", "llama", "qwen_20cores", "2rows", "h17", "32rows"],
)
def test_sharded_values(device, shape, cores, fp32):
    _run(device, shape, fp32=fp32, cores=cores)


@pytest.mark.parametrize("rows_in_flight", [1, 3, 4])
def test_combine_lookahead(device, monkeypatch, rows_in_flight):
    """The combine's lookahead knob at its other settings, on 8 tile-rows over 4 cores."""
    monkeypatch.setattr(artifacts, "COMBINE_ROWS_IN_FLIGHT", rows_in_flight)
    _run(device, (1, 1, 256, 256), cores=4)


@pytest.mark.parametrize(
    "min_group,shape",
    [(1, (1, 1, 32, 160)), (1, (1, 1, 32, 256)), (64, (1, 1, 32, 2048))],
    ids=["pairwise_odd5", "pairwise_1core", "block_reduce_32cores"],
)
def test_gather_forms(device, monkeypatch, min_group, shape):
    """Both forms of the combiner's sum of full-tile partials on the other side of their threshold: pairwise on
    small groups (an odd one with the zero pad tile, a group of one), the 1 x G reduce on the full grid. Column
    partials are always summed pairwise, so they are off here."""
    monkeypatch.setattr(artifacts, "PAIRWISE_GATHER_MIN_GROUP", min_group)
    monkeypatch.setattr(artifacts, "PARTIAL_REDUCED", False)
    _run(device, shape, cores=1 if shape == (1, 1, 32, 256) else None)


@pytest.mark.parametrize("reduced", [False, True], ids=["tile_partials", "column_partials"])
@pytest.mark.parametrize(
    "shape,cores",
    [((1, 1, 32, 2048), None), ((1, 1, 32, 160), None), ((1, 1, 32, 256), 1), ((1, 1, 256, 256), 4)],
    ids=["32cores", "odd5", "1core", "8rows_4cores"],
)
def test_partial_forms(device, monkeypatch, reduced, shape, cores):
    """Both partial forms (PARTIAL_REDUCED): a whole Σx² tile per core, or a column (each core reduces
    its slice in-tile and sends faces 0 and 2 only), on the full grid, an odd group (the zero pad tile), one core
    and the lookahead."""
    monkeypatch.setattr(artifacts, "PARTIAL_REDUCED", reduced)
    _run(device, shape, cores=cores)


@pytest.mark.parametrize("multicast", [False, True], ids=["unicast", "multicast"])
def test_rinv_fanout(device, monkeypatch, multicast):
    """Both fan-outs of rinv (one unicast write per core, or one multicast per rectangle of the shard grid), on a
    grid that is not a rectangle (20 cores: 8 + 8 + 4)."""
    monkeypatch.setattr(artifacts, "RINV_MULTICAST", multicast)
    _run(device, (1, 1, 32, 2560))


def test_called_twice(device):
    """Call on A, free the result, call on B: every core and every semaphore of the combine ran (and was reset)
    in the first call, or B's result keeps A's values (or the second call hangs)."""
    first = _run(device, (1, 1, 64, 2048), seed=1)
    ttnn.deallocate(first)
    _run(device, (1, 1, 64, 2048), seed=2)


# ---------------------------------------------------------------------------
# Structure: zero copy, the combine on every core
# ---------------------------------------------------------------------------


def test_no_shard_read_through_accessor(device):
    """The sharded program addresses neither shard through a TensorAccessor: x_tiles and out_tiles are borrowed
    from the input's and the output's shards, and no kernel binds the x or out tensor."""
    _, _, x, g = _inputs(device, (1, 1, 32, 2048))
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False))
    )
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    assert rings["x_tiles"].borrowed_from == "x" and rings["out_tiles"].borrowed_from == "out"
    bound = {b.tensor_parameter_name for kern in spec.kernels for b in kern.tensor_bindings}
    assert bound == {"weight"}
    threads = {k.unique_id: k.num_threads for k in spec.kernels}
    # The self-rings program: no reader and no writer; the compute credits nothing and no data-movement kernel binds a
    # ring.
    assert threads == {"weight_reader": 1, "compute": 1, "combine": 1}
    assert all(not k.dfb_bindings for k in spec.kernels if k.unique_id != "compute")
    grid = x.memory_config().shard_spec.grid
    assert all(wu.target_nodes == grid for wu in spec.work_units)


# ---------------------------------------------------------------------------
# The models' arguments and the refusals
# ---------------------------------------------------------------------------


def test_models_call(device):
    """memory_config= the input's own config and the sharded program config the models pass."""
    tx, tg, x, g = _inputs(device, (1, 1, 32, 2048))
    out = rms_norm(x, epsilon=1e-5, weight=g, memory_config=x.memory_config(), program_config=program_config_for(x))
    assert out.memory_config() == x.memory_config()
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))


NOT_THE_SHARD_SHAPE = "must be the input's shard shape in tiles"
SUBBLOCK_NOT_DIVIDING = "must be non-zero and divide block_w"


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"block_w": lambda own: own + 1}, NOT_THE_SHARD_SHAPE),
        ({"block_h": lambda own: own + 1}, NOT_THE_SHARD_SHAPE),
        ({"subblock_w": 0}, SUBBLOCK_NOT_DIVIDING),
        ({"subblock_w": 3}, SUBBLOCK_NOT_DIVIDING),
        ({"compute_with_storage_grid_size": (1, 1)}, "does not hold the input's shard grid"),
    ],
    ids=["block_w", "block_h", "subblock0", "subblock_not_dividing", "grid_too_small"],
)
def test_program_config_refused(device, expect_error, fields, message):
    _, _, x, g = _inputs(device, (1, 1, 32, 2048))
    with expect_error(ValueError, message):
        rms_norm(x, epsilon=1e-5, weight=g, program_config=program_config_for(x, **fields))


def test_memory_config_refused(device, expect_error):
    _, _, x, g = _inputs(device, (1, 1, 32, 256), cores=4)
    other = _width_config(device, (1, 1, 32, 256), cores=2)
    for config in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, other):
        with expect_error(ValueError, "a sharded input's result is sharded exactly as the input is"):
            rms_norm(x, epsilon=1e-5, weight=g, memory_config=config)


# ---------------------------------------------------------------------------
# One device session
# ---------------------------------------------------------------------------


def test_session(device):
    """The sharded program after the interleaved one and after a tt-metal program, and a tt-metal program
    (to_layout, untagged transfers) after it; values checked each time."""
    torch.manual_seed(9)
    ti = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, 4, 32, dtype=torch.bfloat16)
    xi = ttnn.from_torch(ti, layout=ttnn.TILE_LAYOUT, device=device)
    gi = ttnn.from_torch(tg, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    assert_close(ttnn.to_torch(rms_norm(xi, epsilon=1e-5, weight=gi)), reference(ti, 1e-5, weight=tg))
    _run(device, (1, 1, 32, 2048), seed=3)
    b = ttnn.to_layout(ttnn.to_layout(xi, ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert torch.equal(ttnn.to_torch(b), ti)
    tx, tg2, x, g = _inputs(device, (1, 1, 32, 2560), seed=4)
    out = rms_norm(x, epsilon=1e-5, weight=g)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(ttnn.sharded_to_interleaved(out), ttnn.ROW_MAJOR_LAYOUT)))
    assert_close(got, reference(tx, 1e-5, weight=tg2))
    assert_close(ttnn.to_torch(rms_norm(xi, epsilon=1e-5, weight=gi)), reference(ti, 1e-5, weight=tg))


# ---------------------------------------------------------------------------
# Block sharding: one combine group per row block of cores
# ---------------------------------------------------------------------------


def _block_config(device, shape, grid=None, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    """A block-sharded L1 config over as many cores as divide the tensor evenly, or one over `grid` = (row blocks, column
    slices) in `orientation` (ROW_MAJOR: row blocks down the grid's rows; COL_MAJOR: down its columns)."""
    if grid is None:
        return sharded_memory_config("block", tuple(shape), ttnn.TILE_LAYOUT, device)
    down, across = grid
    rows = -(-shape[-2] // 32) * 32 * (shape[0] * shape[1] if len(shape) == 4 else 1)
    width = -(-shape[-1] // 32) * 32
    nx, ny = (across, down) if orientation == ttnn.ShardOrientation.ROW_MAJOR else (down, across)
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    spec = ttnn.ShardSpec(cores, [rows // down, width // across], orientation)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


def _run_block(device, shape, *, eps=1e-5, fp32=False, seed=0, residual=False, **placement):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, -(-shape[-1] // 32), 32, dtype=torch.bfloat16)
    config = _block_config(device, shape, **placement)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    g = ttnn.from_torch(
        tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    kwargs, expected_in = {}, tx
    if residual:
        tr = torch.randn(*shape, dtype=torch.bfloat16)
        kwargs["residual_input_tensor"] = ttnn.from_torch(
            tr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
        )
        expected_in = tx.double() + tr.double()
    out = rms_norm(x, epsilon=eps, weight=g, compute_kernel_config=_config(fp32), **kwargs)
    assert out.memory_config() == x.memory_config()  # sharded exactly as the input
    assert_close(ttnn.to_torch(out), reference(expected_in, eps, weight=tg))
    return out


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,grid",
    [
        ((1, 1, 64, 2048), None),  # the models' short prompt: 2 row blocks of 8 cores, 8 tiles each
        ((1, 1, 64, 128), None),  # 2 row blocks of 4 cores, 1 tile each
        ((4, 8, 47, 256), None),  # padded rows: 4 row blocks of 16 tile-rows (the lookahead), 8 cores each
        ((1, 1, 128, 160), (4, 5)),  # an odd group (the gather pad tile) in every row block
        ((1, 1, 128, 256), (4, 1)),  # groups of one core: each combines its own rows
        ((1, 1, 32, 256), (1, 1)),  # one core
        ((1, 1, 256, 2560), (2, 8)),  # 4 tile-rows per shard, 10 tiles each
    ],
    ids=["models_2x8", "2x4", "h47_4x8", "odd_4x5", "column_4x1", "1core", "2x8_4rows"],
)
def test_block_values(device, shape, grid, fp32):
    _run_block(device, shape, fp32=fp32, grid=grid)


def test_block_col_major(device):
    """COL_MAJOR orientation: row blocks run down the grid's columns, so each combine group is a column of cores."""
    _run_block(device, (1, 1, 96, 256), grid=(3, 4), orientation=ttnn.ShardOrientation.COL_MAJOR)


@pytest.mark.parametrize("multicast", [False, True], ids=["unicast", "multicast"])
def test_block_rinv_fanout(device, monkeypatch, multicast):
    monkeypatch.setattr(artifacts, "RINV_MULTICAST", multicast)
    _run_block(device, (1, 1, 128, 1024), grid=(4, 8))


def test_block_residual(device):
    _run_block(device, (1, 1, 64, 256), residual=True)


def test_block_called_twice(device):
    """Every group's combine ran and reset its semaphores: B's result is not A's, and the second call does not hang."""
    first = _run_block(device, (1, 1, 128, 1024), seed=1, grid=(4, 8))
    ttnn.deallocate(first)
    _run_block(device, (1, 1, 128, 1024), seed=2, grid=(4, 8))


def test_block_structure(device):
    """Zero copy on every core, and one combine group per row block, each its row of cores in slice order."""
    shape = (1, 1, 64, 2048)
    x = ttnn.from_torch(
        torch.randn(*shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_block_config(device, shape),
    )
    g = ttnn.from_torch(
        torch.randn(1, 1, 64, 32, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    blocking = artifacts.select_blocking(x, g, out)
    assert blocking.regime == "sharded"
    assert [[(c.x, c.y) for c in group] for group in blocking.groups] == [[(i, y) for i in range(8)] for y in (0, 1)]
    spec, _, _ = artifacts.create_program_artifacts(
        x, g, out, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False))
    )
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    assert rings["x_tiles"].borrowed_from == "x" and rings["out_tiles"].borrowed_from == "out"
    assert {b.tensor_parameter_name for kern in spec.kernels for b in kern.tensor_bindings} == {"weight"}
    assert {k.unique_id: k.num_threads for k in spec.kernels} == {"weight_reader": 1, "compute": 1, "combine": 1}
    assert all(not k.dfb_bindings for k in spec.kernels if k.unique_id != "compute")  # the self-rings program
    assert all(wu.target_nodes == x.memory_config().shard_spec.grid for wu in spec.work_units)


def test_block_models_call_and_refusals(device, expect_error):
    """The models' arguments (their own config, the sharded program config), and the refusal of a program config or a
    memory config that does not describe the input, on a block shard."""
    shape = (1, 1, 64, 2048)
    torch.manual_seed(5)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, 64, 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_block_config(device, shape)
    )
    g = ttnn.from_torch(tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = rms_norm(x, epsilon=1e-5, weight=g, memory_config=x.memory_config(), program_config=program_config_for(x))
    assert_close(ttnn.to_torch(out), reference(tx, 1e-5, weight=tg))
    for fields, message in (
        ({"block_h": lambda own: own + 1}, NOT_THE_SHARD_SHAPE),
        ({"block_w": lambda own: own + 1}, NOT_THE_SHARD_SHAPE),
        ({"subblock_w": 3}, SUBBLOCK_NOT_DIVIDING),
    ):
        with expect_error(ValueError, message):
            rms_norm(x, epsilon=1e-5, weight=g, program_config=program_config_for(x, **fields))
    with expect_error(ValueError, "a sharded input's result is sharded exactly as the input is"):
        rms_norm(x, epsilon=1e-5, weight=g, memory_config=ttnn.L1_MEMORY_CONFIG)


def test_block_session(device):
    """The block-sharded program after the width-sharded and interleaved ones, and a tt-metal program after it."""
    _run(device, (1, 1, 32, 2048), seed=6)
    out = _run_block(device, (1, 1, 64, 2048), seed=7)
    tiled = ttnn.to_torch(out)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(ttnn.sharded_to_interleaved(out), ttnn.ROW_MAJOR_LAYOUT)))
    assert torch.equal(got, tiled)
    _run_block(device, (4, 8, 47, 256), seed=8)


# ---------------------------------------------------------------------------
# In place: a sharded program config with `inplace=True`.
# The result is packed over the input's own shards (out_tiles borrowed from the input's shard) and the input itself
# is returned; no second tensor is allocated. Width and block shards, one tile-row and many (the combine's lookahead
# reads row r + D after row r is written), a normalize block narrower than the shard (k < Wt, ragged), a residual,
# both DEST widths; the structure (no "out" tensor); one device session.
# ---------------------------------------------------------------------------


def _make_inplace(device, shape, config, seed, residual):
    torch.manual_seed(seed)
    tx = torch.randn(*shape, dtype=torch.bfloat16)
    tg = torch.randn(1, 1, -(-shape[-1] // 32), 32, dtype=torch.bfloat16)
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    g = ttnn.from_torch(
        tg, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    kwargs, expected_in = {}, tx
    if residual:
        tr = torch.randn(*shape, dtype=torch.bfloat16)
        kwargs["residual_input_tensor"] = ttnn.from_torch(
            tr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
        )
        expected_in = tx.double() + tr.double()
    return x, g, kwargs, reference(expected_in, 1e-5, weight=tg)


def _run_inplace(device, shape, config, *, fp32=False, seed=0, residual=False):
    x, g, kwargs, expected = _make_inplace(device, shape, config, seed, residual)
    address = x.buffer_address()
    out = rms_norm(
        x,
        epsilon=1e-5,
        weight=g,
        compute_kernel_config=_config(fp32),
        program_config=program_config_for(x, inplace=True),
        **kwargs,
    )
    assert out.buffer_address() == address and out.memory_config() == x.memory_config()  # the input, no new tensor
    held = ttnn.to_torch(x)
    assert torch.equal(held, ttnn.to_torch(out))  # the result is in the input
    assert_close(held, expected)
    return out


@pytest.mark.parametrize("fp32", [False, True], ids=["dest16", "dest32"])
@pytest.mark.parametrize(
    "shape,cores",
    [
        ((1, 1, 32, 2048), None),  # the models' call: one tile-row on the full grid
        ((1, 1, 256, 256), 4),  # 8 tile-rows per shard: the lookahead reads rows already written beside
    ],
    ids=["models", "8rows_4cores"],
)
def test_inplace_width(device, shape, cores, fp32):
    _run_inplace(device, shape, _width_config(device, shape, cores), fp32=fp32)


@pytest.mark.parametrize(
    "shape,grid,residual",
    [
        ((1, 1, 64, 2048), None, False),  # the models' short prompt, block-sharded
        ((1, 1, 256, 2560), (2, 8), False),  # 4 tile-rows per shard, 10 tiles each
        ((1, 1, 64, 256), None, True),  # a residual: x is read once, by the add, before out lands on it
    ],
    ids=["models_2x8", "2x8_4rows", "residual"],
)
def test_inplace_block(device, shape, grid, residual):
    _run_inplace(device, shape, _block_config(device, shape, grid=grid), residual=residual)


def test_inplace_narrow_block(device, monkeypatch):
    """k < Wt with a ragged last block: x * gamma of block b + 1 reads x columns block b's output does not touch."""
    monkeypatch.setattr(artifacts, "_FORCE_NORM_BLOCK_TILES", 3)
    shape = (1, 1, 256, 2560)
    _run_inplace(device, shape, _block_config(device, shape, grid=(2, 8)))


def test_inplace_structure(device):
    """out_tiles is borrowed from the input's shard, beside x_tiles; the program has no "out" tensor and the input is
    the last tensor (the one generic_op returns)."""
    shape = (1, 1, 64, 2048)
    x, g, _, _ = _make_inplace(device, shape, _block_config(device, shape), 0, False)
    spec, _, indices = artifacts.create_program_artifacts(
        x, g, x, epsilon=1e-5, config=artifacts.resolve_compute_config(_config(False))
    )
    rings = {d.unique_id: d for d in spec.dataflow_buffers}
    assert rings["x_tiles"].borrowed_from == "x" and rings["out_tiles"].borrowed_from == "x"
    assert {t.unique_id for t in spec.tensor_parameters} == {"x", "weight"}
    assert indices == {"weight": 0, "x": 1}


def test_inplace_session(device):
    """In place after an out-of-place sharded call on the same shards' geometry, and a tt-metal program after it."""
    shape = (1, 1, 32, 2048)
    config = _width_config(device, shape)
    x, g, _, expected = _make_inplace(device, shape, config, 3, False)
    before = ttnn.to_torch(x)
    first = rms_norm(x, epsilon=1e-5, weight=g, program_config=program_config_for(x))
    assert_close(ttnn.to_torch(first), expected)
    assert torch.equal(ttnn.to_torch(x), before)  # inplace=False leaves the input alone
    out = _run_inplace(device, shape, config, seed=4)
    got = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(ttnn.sharded_to_interleaved(out), ttnn.ROW_MAJOR_LAYOUT)))
    assert torch.equal(got, ttnn.to_torch(out))

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The self-rings program (`self_rings`): a sharded call of one format without a bias and a residual runs a program with no ring
between a data-movement kernel and the compute. The compute keeps x_tiles, out_tiles (its shards) and one scratch ring
as self-loops; the weight reader and the combine kernel bind no ring, address the scratch ring by its L1 address and
hand over through semaphore words; there is no reader and no writer kernel.

Structure (host only): the program's kernels, rings and semaphores on the calls that take the form and on those that
keep the cross-ring program; the predicate `takes_self_rings` against the builder's decision. Values against float64
in one device
session: the form after another program, twice, with other group sizes in between, several rows a core, block
sharding, in place, no weight, and before a program of tt-metal's own (`ttnn.to_layout`): the semaphore words a run
leaves behind are the next run's.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import default_compute_kernel_config

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    assert_close,
    memory_config_for,
    program_config_for,
    reference,
)

D32 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)


def _tensors(device, shape, placement, weight=True, bias=False, residual=False, wdtype=ttnn.bfloat16):
    config = memory_config_for(device, shape, placement)
    x = ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
    )
    vec = lambda given: (
        ttnn.from_torch(
            torch.zeros(1, 1, -(-shape[-1] // 32), 32),
            dtype=wdtype,  # noqa: E731
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if given
        else None
    )
    r = (
        ttnn.from_torch(
            torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
        )
        if residual
        else None
    )
    return x, vec(weight), vec(bias), r


CALLS = {
    # name: (shape, placement, keywords of _tensors, takes the self-rings program)
    "width": ((1, 1, 32, 2048), "width", {}, True),
    "width_4rows": ((1, 1, 128, 2048), "width", {}, True),
    "block": ((1, 1, 64, 2048), "block", {}, True),
    "no_weight": ((1, 1, 32, 2048), "width", {"weight": False}, True),
    "bias": ((1, 1, 32, 2048), "width", {"bias": True}, False),
    "residual": ((1, 1, 64, 2048), "width", {"residual": True}, False),
    "two_formats": ((1, 1, 32, 2048), "width", {"wdtype": ttnn.float32}, False),
    "w_partial": ((1, 1, 64, 519), "width", {}, False),
    "split": ((1, 1, 32, 2048), "DRAM", {}, False),
    "rows": ((1, 1, 32, 128), "L1", {}, False),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_program(device, name):
    shape, placement, kwargs, expected = CALLS[name]
    x, w, b, r = _tensors(device, shape, placement, **kwargs)
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    config = artifacts.resolve_compute_config(default_compute_kernel_config())
    spec, _, _ = artifacts.create_program_artifacts(x, w, out, epsilon=1e-5, config=config, residual=r, bias=b)
    kernels = {k.unique_id: k for k in spec.kernels}
    rings = {d.unique_id for d in spec.dataflow_buffers}
    blocking = artifacts.select_blocking(x, w, out, residual=r, bias=b)
    # The rows program of a one-engine L1 call has its own ring-less form (test_rms_norm_rows_self_rings.py)
    rows_self = artifacts.takes_rows_self_rings(x, w, out, blocking, r, b, config)
    assert rows_self == (name == "rows")
    assert (artifacts.SCRATCH in rings) == (expected or rows_self)
    assert artifacts.takes_self_rings(x, w, out, blocking, r, b, config) == expected
    if not expected:
        assert "reader" in kernels and "writer" in kernels
        return
    assert kernels["compute"].compile_time_args["early_pop"] == 0
    assert rings == {artifacts.X_TILES, artifacts.OUT_TILES, artifacts.SCRATCH}
    assert set(kernels) == ({"compute", "combine"} | ({"weight_reader"} if w is not None else set()))
    assert all(not k.dfb_bindings for uid, k in kernels.items() if uid != "compute")
    bound = sorted(
        (b_.dfb_spec_name, str(b_.endpoint_type).rsplit(".", 1)[-1]) for b_ in kernels["compute"].dfb_bindings
    )
    assert bound == sorted((n, role) for n in rings for role in ("CONSUMER", "PRODUCER"))
    Wt, D = blocking.Wt, blocking.rows_in_flight
    scratch = next(d for d in spec.dataflow_buffers if d.unique_id == artifacts.SCRATCH)
    assert scratch.num_entries == (2 * Wt if w is not None else 0) + 3 * D
    words = {s.unique_id for s in spec.semaphores}
    # rinv's count rides its tile: no rinv_arrived and no rinv_count word
    assert {artifacts.SEM_PARTIAL_READY, artifacts.SEM_RINV_READY, artifacts.SEM_RING_BASE} <= words
    assert artifacts.SEM_RINV not in words
    assert ({artifacts.SEM_WEIGHTS_READY, artifacts.SEM_RING_BASE_W} <= words) == (w is not None)
    # every word has one binder kernel: one bound by two kernels of a one-core program would leave L1
    binders = [b_.semaphore_spec_name for k in spec.kernels for b_ in k.semaphore_bindings]
    assert sorted(binders) == sorted(words)


def test_dest_window(device):
    """The two multiply passes of the self-rings program take NORM_DEST_BLOCK_TILES tiles a DEST window on bfloat16
    tiles and one on float32 tiles; the cross-ring combine programs keep one."""
    config = artifacts.resolve_compute_config(default_compute_kernel_config())

    def built(x, w, b=None):
        out = ttnn.allocate_tensor_on_device(x.spec, device)
        spec, _, _ = artifacts.create_program_artifacts(x, w, out, epsilon=1e-5, config=config, bias=b)
        compute = next(k for k in spec.kernels if k.unique_id == "compute")
        blocking = artifacts.select_blocking(x, w, out, bias=b)
        self_rings = artifacts.takes_self_rings(x, w, out, blocking, None, b, config)
        # The combiner's first statistic is run once dry, where no lookahead uses its window
        dry = compute.compile_time_args.get("sr_dry_stat", 0)
        assert bool(dry) == (self_rings and blocking.rows_in_flight == 1)
        return compute.compile_time_args["norm_dest_block"]

    x, w, _, _ = _tensors(device, (1, 1, 32, 2048), "width")
    assert built(x, w) == artifacts.NORM_DEST_BLOCK_TILES
    x4, w4, _, _ = _tensors(device, (1, 1, 128, 2048), "width")  # a lookahead: no dry statistic
    assert built(x4, w4) == artifacts.NORM_DEST_BLOCK_TILES
    assert not artifacts.self_rings_dry_statistic(artifacts.select_blocking(x4, w4, x4))
    assert artifacts.self_rings_dry_statistic(artifacts.select_blocking(x, w, x))
    xb, wb, bb, _ = _tensors(device, (1, 1, 32, 2048), "width", bias=True)  # the cross-ring combine program
    assert built(xb, wb, bb) == 1
    shape = (1, 1, 32, 2048)
    xf = ttnn.from_torch(
        torch.zeros(shape),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config_for(device, shape, "width"),
    )
    wf = ttnn.from_torch(
        torch.zeros(1, 1, 64, 32),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert artifacts.takes_self_rings(xf, wf, xf, artifacts.select_blocking(xf, wf, xf), config=config)
    assert built(xf, wf) == 1  # float32 tiles: one tile a window


def _values(device, shape, placement, *, weight=True, inplace=False, cfg=D32, seed=0):
    torch.manual_seed(seed)
    W = shape[-1]
    config = memory_config_for(device, shape, placement)
    tx = as_stored(torch.randn(*shape), ttnn.bfloat16, ttnn.TILE_LAYOUT).float()
    x = ttnn.from_torch(tx, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    tg = torch.randn(1, 1, W // 32, 32, dtype=torch.bfloat16)
    kwargs = {}
    if weight:
        kwargs["weight"] = ttnn.from_torch(
            tg.float(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    if inplace:
        kwargs["program_config"] = program_config_for(x, inplace=True)
    sharded = placement in ("width", "block")
    out = rms_norm(x, epsilon=1e-5, compute_kernel_config=cfg, memory_config=config if sharded else None, **kwargs)
    return out, reference(tx, 1e-5, weight=tg if weight else None)


def _check(out, exact, name):
    assert_close(ttnn.to_torch(out), exact)


def test_one_session(device):
    """Programs one after another in one device session: every word a self-rings run leaves is the next run's."""
    steps = [
        ("rows_l1", dict(shape=(1, 1, 32, 128), placement="L1")),  # another program first
        ("width_32", dict(shape=(1, 1, 32, 2048), placement="width")),
        ("width_32_again", dict(shape=(1, 1, 32, 2048), placement="width", seed=1)),
        ("width_20", dict(shape=(1, 1, 32, 2560), placement="width")),  # another group size
        ("width_4rows", dict(shape=(1, 1, 128, 2048), placement="width")),  # two rows in flight
        ("width_6tiles", dict(shape=(1, 1, 32, 6144), placement="width")),  # a ragged DEST window: 4 + 2
        ("block_2groups", dict(shape=(1, 1, 64, 2048), placement="block")),
        ("width_default_cfg", dict(shape=(1, 1, 32, 2048), placement="width", cfg=None)),
        ("no_weight", dict(shape=(1, 1, 32, 2048), placement="width", weight=False)),
        ("inplace", dict(shape=(1, 1, 64, 2048), placement="width", inplace=True)),
        ("split_dram", dict(shape=(1, 1, 32, 2048), placement="DRAM")),  # the cross-ring combine program
        ("width_32_last", dict(shape=(1, 1, 32, 2048), placement="width", seed=2)),
    ]
    for name, kwargs in steps:
        out, exact = _values(device, **kwargs)
        _check(out, exact, name)
    # a program of tt-metal's own behind it (the transaction tags are handed back)
    row_major = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    _check(row_major, exact, "to_layout")

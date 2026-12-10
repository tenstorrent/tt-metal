# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The rows self-rings program (`rows_self_rings`): a rows call on one NEO a cluster whose input and result are interleaved in L1, in the
compute's format, without a bias and a residual, runs a program with no ring between a data-movement kernel and the
compute. The compute keeps one scratch ring as a self-loop; the reader, the weight reader and the writer
(rms_norm_rows_self.cpp, a kernel a job) bind no ring, address the scratch ring by its L1 address and hand over through
semaphore words.

Structure (host only): the program's kernels, rings and semaphores on the calls that take the form and on those that
keep the cross-ring program; the predicate `takes_rows_self_rings` against the builder's decision. Values in one device session: the form
against the cross-ring program bit for bit (the builder's switch turned off), after another program, twice, one and
several rows a cluster, with and without a weight, with the op's sharded self-rings program in between (its semaphores
have the same ids), and before a program of tt-metal's own (`ttnn.to_layout`): the semaphore words a run leaves behind
are the next run's.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import default_compute_kernel_config

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    memory_config_for,
    pcc as pcc_of,
    reference,
)

D32 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)


def _tensors(
    device,
    shape,
    placement,
    weight=True,
    bias=False,
    residual=False,
    dtype=ttnn.bfloat16,
    wdtype=None,
    values=False,
    **_,
):
    config = memory_config_for(device, shape, placement)
    torch.manual_seed(sum(shape))
    make = torch.randn if values else torch.zeros
    x = ttnn.from_torch(make(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
    vec = lambda given: (
        ttnn.from_torch(
            make(1, 1, -(-shape[-1] // 32), 32),
            dtype=wdtype or dtype,  # noqa: E731
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if given
        else None
    )
    r = (
        ttnn.from_torch(make(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        if residual
        else None
    )
    return x, vec(weight), vec(bias), r


CALLS = {
    # name: (shape, placement, keywords of _tensors and `out` (where the result goes), takes the rows self-rings program)
    "qwen_32x128": ((1, 1, 32, 128), "L1", {}, True),
    "qwen_8x128": ((1, 1, 8, 128), "L1", {}, True),
    "no_weight": ((1, 1, 32, 128), "L1", {"weight": False}, True),
    "float32": ((1, 1, 32, 128), "L1", {"dtype": ttnn.float32}, True),
    "rows_32_clusters": ((1, 1, 1024, 128), "L1", {}, True),
    "one_tile": ((1, 1, 32, 32), "L1", {}, True),
    "dram_input": ((1, 1, 32, 128), "DRAM", {}, False),
    "dram_result": ((1, 1, 32, 128), "L1", {"out": "DRAM"}, False),
    "bias": ((1, 1, 32, 128), "L1", {"bias": True}, False),
    "residual": ((1, 1, 32, 128), "L1", {"residual": True}, False),
    "two_formats": ((1, 1, 32, 128), "L1", {"wdtype": ttnn.float32}, False),
    "w_partial": ((1, 1, 32, 100), "L1", {}, False),
    "two_neos": ((1, 1, 2048, 128), "L1", {}, False),
    "sharded": ((1, 1, 32, 2048), "width", {}, False),
}


@pytest.mark.parametrize("name", list(CALLS))
def test_program(device, name):
    shape, placement, kwargs, expected = CALLS[name]
    x, w, b, r = _tensors(device, shape, placement, **kwargs)
    out_config = ttnn.DRAM_MEMORY_CONFIG if kwargs.get("out") == "DRAM" else None
    out = (
        ttnn.from_torch(
            torch.zeros(shape), dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=out_config
        )
        if out_config
        else ttnn.allocate_tensor_on_device(x.spec, device)
    )
    config = artifacts.resolve_compute_config(default_compute_kernel_config())
    blocking = artifacts.select_blocking(x, w, out, residual=r, bias=b)
    spec, _, _ = artifacts.create_program_artifacts(
        x, w, out, epsilon=1e-5, config=config, blocking=blocking, residual=r, bias=b
    )
    kernels = {k.unique_id: k for k in spec.kernels}
    rings = {d.unique_id for d in spec.dataflow_buffers}
    assert (spec.name == "rms_norm_rows_self") == expected
    assert artifacts.takes_rows_self_rings(x, w, out, blocking, r, b, config) == expected
    if not expected:
        assert artifacts.X_TILES in rings  # the cross-ring program, or the sharded self-rings one: its own x ring
        return
    has_gamma = w is not None
    assert set(kernels) == {"reader", "compute", "writer"} | ({"weight_reader"} if has_gamma else set())
    movers = [k for uid, k in kernels.items() if uid != "compute"]
    assert all(
        not k.dfb_bindings and str(k.source).endswith("rms_norm_rows_self.cpp") and k.num_threads == 1 for k in movers
    )
    assert rings == {artifacts.SCRATCH}
    bound = sorted(
        (b_.dfb_spec_name, str(b_.endpoint_type).rsplit(".", 1)[-1]) for b_ in kernels["compute"].dfb_bindings
    )
    assert bound == [(artifacts.SCRATCH, "CONSUMER"), (artifacts.SCRATCH, "PRODUCER")]
    scratch = next(d for d in spec.dataflow_buffers if d.unique_id == artifacts.SCRATCH)
    entries, slots = artifacts.rows_self_rings_layout(blocking.Wt, has_gamma, max(blocking.counts.values()))
    assert scratch.num_entries == entries == (2 * blocking.Wt if has_gamma else 0) + 2 * slots * blocking.Wt + 1
    # Every word has ONE binder kernel (a word two kernels of a node bind is given the cached pool, which the
    # compute cannot reach), and the compute binds none.
    words = {s.unique_id for s in spec.semaphores}
    binders = [b_.semaphore_spec_name for k in spec.kernels for b_ in k.semaphore_bindings]
    assert sorted(binders) == sorted(words) and not kernels["compute"].semaphore_bindings
    assert len(words) <= 16


VALUE_CALLS = [
    # name, shape, keywords of _tensors, compute config (None: the op's default), forced thread plan
    ("qwen_32x128", (1, 1, 32, 128), {}, D32, None),
    ("qwen_8x128_default", (1, 1, 8, 128), {}, None, None),
    ("no_weight", (1, 1, 32, 128), {"weight": False}, D32, None),
    ("float32", (1, 1, 32, 128), {"dtype": ttnn.float32}, D32, None),
    ("rows_32_clusters", (1, 1, 1024, 128), {}, D32, None),
    ("rows_3_a_cluster", (1, 1, 3072, 128), {}, D32, (1, 1, 1)),
    ("rows_5_a_cluster_no_weight", (1, 5, 1024, 64), {"weight": False}, None, (1, 1, 1)),
]


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t.view(torch.int32)


def test_one_session(device):
    """Every program one after another in one device session: the form twice, the cross-ring program of the same call
    (the builder's switch off), the op's sharded self-rings program, and tt-metal's own program behind them."""
    sshape = (1, 1, 32, 2048)
    xs, gs, _, _ = _tensors(device, sshape, "width", values=True)
    ref_s = None
    for name, shape, kwargs, cfg, plan in VALUE_CALLS:
        x, g, _, _ = _tensors(device, shape, "L1", values=True, **kwargs)
        call = lambda: rms_norm(x, epsilon=1e-6, weight=g, compute_kernel_config=cfg)  # noqa: E731
        artifacts._FORCE_THREAD_PLAN = plan
        try:
            config = artifacts.resolve_compute_config(cfg or default_compute_kernel_config())
            assert artifacts.takes_rows_self_rings(x, g, x, artifacts.select_blocking(x, g, x), config=config), name
            first, second = call(), call()
            artifacts.ROWS_SELF_RINGS = False
            try:
                cross = ttnn.to_torch(call())  # the cross-ring program of the same call, the same plan
            finally:
                artifacts.ROWS_SELF_RINGS = True
            third = call()
        finally:
            artifacts._FORCE_THREAD_PLAN = None
        rm = ttnn.to_torch(ttnn.to_layout(third, ttnn.ROW_MAJOR_LAYOUT))
        got_s = ttnn.to_torch(rms_norm(xs, epsilon=1e-5, weight=gs, memory_config=xs.memory_config()))
        ref_s = got_s if ref_s is None else ref_s
        assert int((_bits(got_s) != _bits(ref_s)).sum().item()) == 0, f"{name}: the sharded program behind it differs"
        exact = reference(ttnn.to_torch(x), 1e-6, weight=ttnn.to_torch(g) if g is not None else None)
        for label, t in (
            ("first", ttnn.to_torch(first)),
            ("second", ttnn.to_torch(second)),
            ("after the cross-ring program", ttnn.to_torch(third)),
            ("after to_layout", rm),
        ):
            differ = int((_bits(t) != _bits(cross)).sum().item())
            assert differ == 0, f"{name}, {label}: {differ} of {t.numel()} elements differ from the cross-ring program"
        pcc = pcc_of(cross, exact)
        assert pcc > 0.999, f"{name}: pcc {pcc}"

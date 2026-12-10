# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The early release (`early_pop`): on a combine regime a core releases its shard and its gamma slice right after its
last x * gamma, ahead of the wait for the last row's rinv, where its slice is at most EARLY_POP_MAX_SLICE_TILES tiles
wide.

A sharded call of one format without a bias and a residual runs the self-rings program, which has no such rings (its
shards are never credited, its gamma slice is tiles of the scratch ring): the knob stands on the width split and on the
sharded calls that keep the rings (a bias, a residual, W % 32 != 0, two formats).

Structure (host only): the compute's compile-time argument on both sides of the knob and on the rows path. Values
against float64 where the release moved (one and several rows a core, a residual, a bias, in place, both DEST widths,
float32, the width split) and just past the knob (a slice of 8 tiles), each twice in one device session: a ring left
unreleased by the first call stops the second.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.rms_norm import rms_norm
from ttnn.operations.generated.rms_norm import rms_norm_program_artifacts as artifacts
from ttnn.operations.generated.rms_norm.rms_norm import default_compute_kernel_config

from tests.ttnn.unit_tests.operations.generated.rms_norm.rms_norm_test_utils import (
    as_stored,
    memory_config_for,
    pcc as pcc_of,
    program_config_for,
    reference,
    relative_rms,
)

D32 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False)


def _early_pop(device, shape, placement, weight=True, bias=False):
    x = ttnn.from_torch(
        torch.zeros(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config_for(device, shape, placement),
    )
    w, b = (
        ttnn.from_torch(
            torch.zeros(1, 1, shape[-1] // 32, 32),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if given
        else None
        for given in (weight, bias)
    )
    out = ttnn.allocate_tensor_on_device(x.spec, device)
    spec, _, _ = artifacts.create_program_artifacts(
        x, w, out, epsilon=1e-5, config=artifacts.resolve_compute_config(default_compute_kernel_config()), bias=b
    )
    compute = next(k for k in spec.kernels if k.unique_id == "compute")
    return dict(compute.compile_time_args)["early_pop"]


@pytest.mark.parametrize(
    "shape,placement,weight,bias,expected",
    [
        ((1, 1, 32, 2048), "width", True, True, 1),  # 2 tiles a core, a bias: the rings of the cross-ring program
        ((1, 1, 32, 2560), "width", True, True, 1),  # 4 tiles a core: the knob's value
        ((1, 1, 32, 2048), "DRAM", True, False, 1),  # the width split, 4 tiles a core
        ((1, 1, 64, 2048), "block", True, True, 0),  # 8 tiles a core: past the limit, released at the kernel's end
        ((1, 1, 32, 2048), "width", True, False, 0),  # self_rings: no ring to release
        ((1, 1, 32, 2048), "width", False, False, 0),  # no weight: the * rinv pass reads x
        ((1, 1, 32, 128), "L1", True, False, 0),  # the rows path: nothing waits after the last x * gamma
    ],
)
def test_knob(device, shape, placement, weight, bias, expected):
    assert artifacts.EARLY_POP_MAX_SLICE_TILES == 4
    assert _early_pop(device, shape, placement, weight, bias) == expected


def _call(
    device, shape, placement, *, cfg=D32, bias=False, residual=False, inplace=False, dtype=ttnn.bfloat16, calls=2
):
    torch.manual_seed(0)
    W = shape[-1]
    config = memory_config_for(device, shape, placement)
    tg = torch.randn(1, 1, W // 32, 32, dtype=torch.bfloat16)
    tb = torch.randn(1, 1, W // 32, 32, dtype=torch.bfloat16)
    wdtype = ttnn.float32 if dtype == ttnn.float32 else ttnn.bfloat16
    kwargs = {
        "weight": ttnn.from_torch(
            tg.float(), dtype=wdtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    }
    if bias:
        kwargs["bias"] = ttnn.from_torch(
            tb.float(), dtype=wdtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    sharded = placement in ("width", "block")
    for call in range(calls):
        tx = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
        x = ttnn.from_torch(tx, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)
        tr = None
        if residual:
            tr = as_stored(torch.randn(*shape), dtype, ttnn.TILE_LAYOUT).float()
            kwargs["residual_input_tensor"] = ttnn.from_torch(
                tr, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config
            )
        if inplace:
            kwargs["program_config"] = program_config_for(x, inplace=True)
        out = rms_norm(x, epsilon=1e-5, compute_kernel_config=cfg, memory_config=config if sharded else None, **kwargs)
        exact = reference(tx, 1e-5, weight=tg, bias=tb if bias else None, residual=tr)
        got = ttnn.to_torch(out).double()
        pcc = pcc_of(got, exact)
        rel_rms = relative_rms(got, exact)
        assert pcc > 0.9995 and rel_rms < 0.02, (call, pcc, rel_rms)


VALUES = {
    "width_2t": dict(shape=(1, 1, 32, 2048), placement="width"),
    "width_2t_default": dict(shape=(1, 1, 32, 2048), placement="width", cfg=None),
    "width_2t_float32": dict(shape=(1, 1, 32, 2048), placement="width", dtype=ttnn.float32),
    "width_4t": dict(shape=(1, 1, 32, 2560), placement="width"),
    "width_2t_4rows": dict(shape=(1, 1, 128, 2048), placement="width"),
    "width_2t_residual": dict(shape=(1, 1, 64, 2048), placement="width", residual=True),
    "width_2t_bias": dict(shape=(1, 1, 32, 2048), placement="width", bias=True),
    "width_2t_inplace": dict(shape=(1, 1, 64, 2048), placement="width", inplace=True),
    "block_2rows_8t": dict(shape=(1, 1, 64, 2048), placement="block"),  # past the knob: at the kernel's end
    "split_dram_4t": dict(shape=(1, 1, 32, 2048), placement="DRAM"),
    "split_l1_4t_residual": dict(shape=(1, 1, 32, 2048), placement="L1", residual=True),
}


@pytest.mark.parametrize("name", list(VALUES))
def test_values_twice(device, name):
    _call(device, **VALUES[name])

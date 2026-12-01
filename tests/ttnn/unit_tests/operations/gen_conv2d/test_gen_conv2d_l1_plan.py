# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 9: the L1 plan fits the L1 the device leaves free for CBs.

The calls of l1_overflow_calls.json (tt-metal's conv2d tests that failed at program creation with a CB
overflow / a CB-vs-L1-buffer clash) run through gen_conv2d_impl on devices opened with several
l1_small_size values, and some of them with an extra L1 tensor allocated before the call.
"""

import json
from pathlib import Path

import pytest
import torch
import ttnn

from ttnn.operations._op_contract import ExcludedCell
from ttnn.operations.gen_conv2d import gen_conv2d_impl, prepare_conv2d_bias, prepare_conv2d_weights
from eval.golden_tests.gen_conv2d.helpers import _tolerance_for, create_ttnn_input_tensor, pytorch_gen_conv2d
from eval.metrics import check_output

CALLS = json.loads((Path(__file__).parent / "l1_overflow_calls.json").read_text())

_DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "fp32": ttnn.float32}
_LAYOUT = {"tile": ttnn.TILE_LAYOUT, "rm": ttnn.ROW_MAJOR_LAYOUT}
_PLACEMENT = {"dram": ttnn.TensorMemoryLayout.INTERLEAVED, "BLOCK_SHARDED": ttnn.TensorMemoryLayout.BLOCK_SHARDED}
_FIDELITY = {
    "LoFi": ttnn.MathFidelity.LoFi,
    "HiFi2": ttnn.MathFidelity.HiFi2,
    "HiFi3": ttnn.MathFidelity.HiFi3,
    "HiFi4": ttnn.MathFidelity.HiFi4,
}


def _host_dtype(d):
    return torch.float32 if d in ("fp32", "bf8") else torch.bfloat16


# An L1 placement whose activation alone takes more than this share of the chip's L1 is uploaded to DRAM
# instead (c0951: a 512x512x256 bf16 activation, 128 MB; tt-metal's test keeps it in DRAM and BLOCK is its
# conv2d's internal shard layout).
L1_INPUT_MAX_SHARE = 0.5


def run_call(device, c, expect_error, extra_l1_bytes=0):
    if c["in_dtype"] == "fp32" and not c["fp32_acc"]:
        # Refinement 8's refusal (EXCLUSIONS: float32 with a 16-bit DEST is lossy); the L1 plan is checked
        # on the same call with fp32 accumulation.
        with expect_error(ExcludedCell, "fp32_dest_acc_en"):
            _run_call(device, c)
        c = dict(c, fp32_acc=True)
    _run_call(device, c, extra_l1_bytes)


def _run_call(device, c, extra_l1_bytes=0):
    torch.manual_seed(0)
    in_dt, w_dt, out_dt = _DT[c["in_dtype"]], _DT[c["w_dtype"]], _DT[c["out_dtype"]]
    in_layout, out_layout = _LAYOUT[c["in_layout"]], _LAYOUT[c["out_layout"]]
    shape = (c["n"], c["h"], c["w"], c["cin"])
    kernel, stride = (c["kh"], c["kw"]), (c["sh"], c["sw"])
    padding, dilation, groups = tuple(c["pad"]), (c["dh"], c["dw"]), c["groups"]
    x = torch.randn(shape, dtype=torch.float32).to(_host_dtype(c["in_dtype"]))
    w = torch.randn(c["cout"], c["cin"] // groups, *kernel, dtype=torch.float32).to(_host_dtype(c["w_dtype"]))
    b = torch.randn(c["cout"], dtype=torch.float32).to(_host_dtype(c["w_dtype"])) if c["bias"] else None
    expected = pytorch_gen_conv2d(
        x.float(),
        w.float(),
        bias=None if b is None else b.float(),
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        out_dtype=torch.float32,
    )

    extra = None
    if extra_l1_bytes:
        # An unrelated L1 tensor allocated before the call: the CB region must end below it.
        rows = max(32, extra_l1_bytes // (32 * 2) // 32 * 32)
        extra = ttnn.from_torch(
            torch.zeros(
                1, 1, rows * device.compute_with_storage_grid_size().x * device.compute_with_storage_grid_size().y, 32
            ),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    placement = _PLACEMENT[c["placement"]]
    grid = device.compute_with_storage_grid_size()
    if x.numel() * 2 > L1_INPUT_MAX_SHARE * grid.x * grid.y * 1024 * 1024:
        placement = ttnn.TensorMemoryLayout.INTERLEAVED
    inp = create_ttnn_input_tensor(x, device, dtype=in_dt, layout=in_layout, memory_layout=placement)
    prep = dict(
        input_shape=shape,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        input_dtype=in_dt,
        input_layout=in_layout,
        input_memory_config=inp.memory_config(),
        weight_dtype=w_dt,
        device=device,
    )
    wt = prepare_conv2d_weights(w, **prep)
    bt = prepare_conv2d_bias(b, **prep) if b is not None else None
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = _FIDELITY[c["fidelity"]]
    cfg.fp32_dest_acc_en = bool(c["fp32_acc"])
    cfg.math_approx_mode = False
    out = gen_conv2d_impl(
        inp,
        wt,
        kernel,
        out_channels=c["cout"],
        bias=bt,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        output_dtype=out_dt,
        output_layout=out_layout,
        compute_kernel_config=cfg,
    )
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=out_dt,
        expected_layout=out_layout,
        tolerance=_tolerance_for(in_dt, w_dt, out_dt, bool(c["fp32_acc"]), _FIDELITY[c["fidelity"]]),
    )
    if extra is not None:
        ttnn.deallocate(extra)


L1_SMALL = [0, 16384, 32768]


@pytest.mark.parametrize(
    "device_params", [{"l1_small_size": s} for s in L1_SMALL], ids=lambda p: f"l1s{p['l1_small_size']}", indirect=True
)
@pytest.mark.parametrize("cid", sorted(CALLS))
def test_l1_overflow_call(device, cid, expect_error):
    """Every call of l1_overflow_calls.json passes with l1_small_size 0 / 16384 / 32768."""
    run_call(device, CALLS[cid]["call"], expect_error)


# One call per kind (DRAM overflow, BLOCK clash, fp32), each with an extra L1 tensor allocated first.
KINDS = ["c0084", "c0940", "c3081"]


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": s} for s in (16384, 32768)],
    ids=lambda p: f"l1s{p['l1_small_size']}",
    indirect=True,
)
@pytest.mark.parametrize("cid", KINDS)
def test_l1_with_extra_l1_tensor(device, cid, expect_error):
    run_call(device, CALLS[cid]["call"], expect_error, extra_l1_bytes=256 * 1024)

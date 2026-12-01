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
_PLACEMENT = {
    "dram": ttnn.TensorMemoryLayout.INTERLEAVED,
    "BLOCK_SHARDED": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    "HEIGHT_SHARDED": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
}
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


def _golden(n, h, w, cin, cout, k, pad, in_dtype, w_dtype, out_dtype, layout, placement, fp32_acc, fidelity):
    return dict(
        n=n, h=h, w=w, cin=cin, cout=cout, kh=k, kw=k, sh=1, sw=1, pad=list(pad), dh=1, dw=1, groups=1, bias=False,
        in_dtype=in_dtype, w_dtype=w_dtype, out_dtype=out_dtype, in_layout=layout, out_layout=layout,
        placement=placement, fp32_acc=fp32_acc, fidelity=fidelity,
    )  # fmt: skip


# The golden suite's largest L1-sharded activations (HEIGHT_SHARDED, golden's own shard builder).
GOLDEN_L1 = {
    "conv2d-024": _golden(6, 184, 320, 64, 64, 3, (1, 1, 1, 1), "bf16", "bf8", "bf16", "rm", "HEIGHT_SHARDED", False, "HiFi2"),
    "conv2d-002": _golden(1, 130, 256, 256, 512, 3, (0, 0, 1, 1), "bf16", "bf16", "bf16", "rm", "HEIGHT_SHARDED", True, "HiFi4"),
    "conv2d-008": _golden(1, 128, 256, 256, 256, 3, (1, 1, 1, 1), "bf8", "bf8", "bf8", "tile", "HEIGHT_SHARDED", True, "LoFi"),
}  # fmt: skip

# One call per kind (DRAM overflow, BLOCK clash, fp32) and the golden L1 cases, each with an extra L1 tensor
# allocated first.
KINDS = {cid: CALLS[cid]["call"] for cid in ("c0084", "c0940", "c3081")} | GOLDEN_L1


@pytest.mark.parametrize(
    "device_params",
    [{"l1_small_size": s} for s in (16384, 32768)],
    ids=lambda p: f"l1s{p['l1_small_size']}",
    indirect=True,
)
@pytest.mark.parametrize("cid", sorted(KINDS))
def test_l1_with_extra_l1_tensor(device, cid, expect_error):
    run_call(device, KINDS[cid], expect_error, extra_l1_bytes=256 * 1024)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], ids=["l1s32768"], indirect=True)
def test_native_flat_lead_fallback(device):
    """c0084 in the native flattened TILE form (tt-metal's test_conv_dram): W_out = 46, so the flat output's
    32-pixel-aligned blocks are 16 output rows (a 5 MB window); only the lead-map fallback (one-row blocks)
    with one-batch fill rings fits the free L1."""
    from ttnn.operations.gen_conv2d import gen_conv2d

    c = CALLS["c0084"]["call"]
    N, H, W, Ci, Co = c["n"], c["h"], c["w"], c["cin"], c["cout"]
    torch.manual_seed(0)
    x = torch.randn(N, H, W, Ci)
    w = torch.randn(Co, Ci, 3, 3)
    b = torch.randn(1, 1, 1, Co)
    ref = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), w, b.reshape(-1)).permute(0, 2, 3, 1)
    Ho, Wo = ref.shape[1], ref.shape[2]
    tx = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, Ci),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = gen_conv2d(
        input_tensor=tx,
        weight_tensor=ttnn.from_torch(w, ttnn.float32),
        bias_tensor=ttnn.from_torch(b, ttnn.float32),
        device=device,
        in_channels=Ci,
        out_channels=Co,
        batch_size=N,
        input_height=H,
        input_width=W,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(0, 0),
        dtype=ttnn.bfloat8_b,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat8_b, output_layout=ttnn.TILE_LAYOUT),
        compute_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        ),
    )
    assert list(out.shape) == [1, 1, N * Ho * Wo, Co]
    got = ttnn.to_torch(out).float().reshape(N, Ho, Wo, Co)
    pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
    assert pcc >= 0.99, pcc


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], ids=["l1s16384"], indirect=True)
def test_no_plan_fits_raises(device, expect_error):
    """With all but ~32 KB of the L1 bank taken by another tensor, no plan fits: a clear host-side error."""
    from ttnn.operations.gen_conv2d.gen_conv2d_program_descriptor import L1PlanError, free_cb_l1_bytes

    grid = device.compute_with_storage_grid_size()
    tiles_per_bank = (free_cb_l1_bytes(device) - 32 * 1024) // 2048
    hog = ttnn.from_torch(
        torch.zeros(1, 1, tiles_per_bank * grid.x * grid.y * 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    assert free_cb_l1_bytes(device) <= 40 * 1024
    with expect_error(L1PlanError, "no L1 plan fits"):
        _run_call(device, CALLS["c2807"]["call"])
    ttnn.deallocate(hog)

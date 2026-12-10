# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""conv2d, regime COL (kernels/conv2d_col_compute.cpp): a NEO a channel tile column, the tap rows sharing window tiles.

The regime is taken where its predicate holds (conv2d_padgrid.col_regime): ResNet-50 layer3's 3x3 convolution on a
batch of 16, at LoFi with 16-bit accumulators, a bias and a row-major input. The values against torch, and against the
STAIR kernel on the same plan (the module switch conv2d_padgrid.COL off: the two add the same products in another
order); the program run a second time on other values (the cluster's flag and landing words, the pack's semaphore and
the rings start again); with and without the ReLU; and the calls of the shape class the regime is not written for
(HiFi4, fp32 accumulation), which run the plan's own regime."""

import importlib

import pytest
import torch

import ttnn
from ttnn.operations.generated.conv2d import conv2d
from ttnn.operations.generated.conv2d import conv2d_padgrid as padgrid
from ttnn.operations.generated.conv2d import planning
from ttnn.operations.generated.conv2d.conv2d import _run

COL_COMPUTE = "conv2d_col_compute.cpp"

# (n, h, w, c_in, c_out): ResNet-50 layer3's 3x3 on a batch of 16, 14 x 14 images (seven padded tile-rows), four
# channel tiles a cluster
LAYER3_3X3_B16 = (16, 14, 14, 256, 256)


def _call(device, n, h, w, c_in, c_out, *, relu=True, seed=0, fidelity=None, fp32=False):
    torch.manual_seed(seed)
    x = torch.randn(n, h, w, c_in).to(torch.bfloat16).float()
    wt = torch.randn(c_out, c_in, 3, 3).to(torch.bfloat16).float()
    b = torch.randn(1, 1, 1, c_out).to(torch.bfloat16).float()
    rows = n * h * w
    grid = device.compute_with_storage_grid_size()
    cores = next(k for k in range(grid.x * grid.y, 0, -1) if rows % k == 0)
    shard = ttnn.create_sharded_memory_config(
        shape=(rows // cores, c_in),
        core_grid=ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    arguments = dict(
        input_tensor=ttnn.from_torch(
            x.reshape(1, 1, rows, c_in),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=shard,
        ),
        weight_tensor=ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        bias_tensor=ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
        device=device,
        in_channels=c_in,
        out_channels=c_out,
        batch_size=n,
        input_height=h,
        input_width=w,
        kernel_size=[3, 3],
        stride=[1, 1],
        padding=[1, 1],
        dilation=[1, 1],
        groups=1,
        dtype=None,
        conv_config=ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16, activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if relu else None
        ),
        compute_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity or ttnn.MathFidelity.LoFi, fp32_dest_acc_en=fp32, math_approx_mode=True
        ),
        memory_config=None,
        slice_config=None,
        return_output_dim=True,
        return_weights_and_bias=True,
    )
    conv = torch.nn.functional.conv2d(torch.nn.functional.pad(x.permute(0, 3, 1, 2), (1, 1, 1, 1)), wt)
    expected = conv.permute(0, 2, 3, 1).reshape(1, 1, -1, c_out).double() + b.double().reshape(1, -1)
    return arguments, torch.relu(expected) if relu else expected


@pytest.fixture
def programs(monkeypatch):
    """The compute kernels' sources of every program the op runs, in order."""
    seen = []
    op_module = importlib.import_module("ttnn.operations.generated.conv2d.conv2d")
    real = op_module._generic_op

    def capture(io, spec, run_args, tensor_indices):
        seen.append({str(k.source).rsplit("/", 1)[-1] for k in spec.kernels if k.unique_id.startswith("compute")})
        return real(io, spec, run_args, tensor_indices)

    monkeypatch.setattr(op_module, "_generic_op", capture)
    return seen


def _figures(got, expected):
    a, b = got.double().flatten(), expected.double().flatten()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    return pcc, ((a - b).pow(2).mean().sqrt() / b.std()).item()


def test_values(device, programs, monkeypatch):
    n, h, w, c_in, c_out = LAYER3_3X3_B16
    arguments, expected = _call(device, n, h, w, c_in, c_out)
    plan = planning.plan_of(split=padgrid.SPLIT_IMAGES_STAIR, **arguments)
    got = ttnn.to_torch(_run(dict(arguments), plan=plan)[0]).double()[..., :c_out]
    assert programs[-1] == {COL_COMPUTE}
    pcc, rms = _figures(got, expected)
    assert pcc >= 0.99 and rms <= 0.13, (pcc, rms)
    # the STAIR kernel on the same plan: the same products, added in another order
    monkeypatch.setattr(padgrid, "COL", False)
    stair = ttnn.to_torch(_run(dict(arguments), plan=plan)[0]).double()[..., :c_out]
    assert COL_COMPUTE not in programs[-1]
    pcc_s, rms_s = _figures(stair, expected)
    pcc_x, rms_x = _figures(got, stair)
    assert rms <= rms_s * 1.05 + 1e-3, "COL is no further from torch than STAIR"
    assert pcc_x >= 0.999 and rms_x <= 0.05, (pcc_x, rms_x)


def test_second_run_other_values(device, programs):
    """The public entry twice, the second time on other values (the cached program): what a launch must start again."""
    n, h, w, c_in, c_out = LAYER3_3X3_B16
    for seed in (0, 1):
        arguments, expected = _call(device, n, h, w, c_in, c_out, seed=seed)
        got = ttnn.to_torch(conv2d(**arguments)[0]).double()[..., :c_out]
        assert programs[-1] == {COL_COMPUTE}
        pcc, rms = _figures(got, expected)
        assert pcc >= 0.99 and rms <= 0.13, (seed, pcc, rms)


@pytest.mark.parametrize("relu", [True, False], ids=["relu", "no_relu"])
def test_variants(device, programs, relu):
    """With and without the ReLU (the packer's). (The op's SUPPORTED has no call without a bias.)"""
    n, h, w, c_in, c_out = LAYER3_3X3_B16
    arguments, expected = _call(device, n, h, w, c_in, c_out, seed=2, relu=relu)
    got = ttnn.to_torch(conv2d(**arguments)[0]).double()[..., :c_out]
    assert programs[-1] == {COL_COMPUTE}
    pcc, rms = _figures(got, expected)
    assert pcc >= 0.99 and rms <= 0.13, (relu, pcc, rms)


def test_switched_off(device, programs, monkeypatch):
    """With the module switch off the public entry runs the plan's own regime."""
    monkeypatch.setattr(padgrid, "COL", False)
    n, h, w, c_in, c_out = LAYER3_3X3_B16
    arguments, expected = _call(device, n, h, w, c_in, c_out)
    got = ttnn.to_torch(conv2d(**arguments)[0]).double()[..., :c_out]
    assert COL_COMPUTE not in programs[-1]
    pcc, rms = _figures(got, expected)
    assert pcc >= 0.99 and rms <= 0.13, (pcc, rms)


@pytest.mark.parametrize("kw", [{"fidelity": ttnn.MathFidelity.HiFi4}, {"fp32": True}], ids=["hifi4", "fp32_dest_acc"])
def test_other_compute_configs(device, programs, kw):
    """The regime is LoFi with 16-bit accumulators: any other compute config of the shape runs the plan's own."""
    n, h, w, c_in, c_out = LAYER3_3X3_B16
    arguments, expected = _call(device, n, h, w, c_in, c_out, seed=3, **kw)
    got = ttnn.to_torch(conv2d(**arguments)[0]).double()[..., :c_out]
    assert programs[-1] and COL_COMPUTE not in programs[-1]
    pcc, rms = _figures(got, expected)
    assert pcc >= 0.99 and rms <= 0.13, (kw, pcc, rms)

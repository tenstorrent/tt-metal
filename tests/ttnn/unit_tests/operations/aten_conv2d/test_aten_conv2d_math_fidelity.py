# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.aten_conv2d's math_fidelity: the matmul's fidelity per call (default HiFi2 bfloat16, HiFi4 float32).

torch-tt runs bfloat16 convolutions at its own fidelity (TT_TTNN_FIDELITY, HiFi3); the Python op took it through the
module global aten_conv2d_device.BF16_MATH_FIDELITY, the native op takes it as an argument. The plan is priced at
HiFi4 whatever the fidelity, so one scratch tensor serves every fidelity.
"""

import torch
import ttnn

from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration import conv2d_support as cs


def _host(t):
    return ttnn.to_torch(t).to(torch.float32)


def _err(actual, expected):
    return float((actual - expected).abs().max())


def test_bf16_fidelity_reaches_the_kernel(device):
    c = cs.Call(device, (2, 16, 14, 14), (32, 16, 3, 3), padding=1, kind="opinfo")
    scratch = ttnn.aten_conv2d_scratch_tensor(c.tx, c.weight, c.tb, **c.kwargs)
    out = {}
    for name, fid in (("default", None), ("HiFi2", ttnn.MathFidelity.HiFi2), ("HiFi3", ttnn.MathFidelity.HiFi3),
                      ("HiFi4", ttnn.MathFidelity.HiFi4), ("LoFi", ttnn.MathFidelity.LoFi)):
        extra = {} if fid is None else {"math_fidelity": fid}
        out[name] = _host(c.run(ttnn.aten_conv2d, scratch_tensor=scratch, **extra))
    # the default is HiFi2, bit for bit
    assert torch.equal(out["default"], out["HiFi2"])
    # the fidelity reaches the compute kernel: LoFi's products differ from HiFi4's, and miss the reference by more
    assert not torch.equal(out["LoFi"], out["HiFi4"])
    assert _err(out["HiFi4"], c.expected) <= _err(out["LoFi"], c.expected)
    assert _err(out["HiFi3"], c.expected) <= _err(out["LoFi"], c.expected)
    for name in ("HiFi2", "HiFi3", "HiFi4"):
        cs.check_output(c.run(ttnn.aten_conv2d, math_fidelity=getattr(ttnn.MathFidelity, name)), c.expected,
                        c.dtype, device=device, what=f"bfloat16 at {name}")


def test_f32_default_is_hifi4(device):
    c = cs.Call(device, (1, 8, 10, 10), (8, 8, 3, 3), dtype=ttnn.float32, padding=1)
    a = _host(c.run(ttnn.aten_conv2d))
    b = _host(c.run(ttnn.aten_conv2d, math_fidelity=ttnn.MathFidelity.HiFi4))
    assert torch.equal(a, b)
    cs.check_output(c.run(ttnn.aten_conv2d), c.expected, c.dtype, device=device)

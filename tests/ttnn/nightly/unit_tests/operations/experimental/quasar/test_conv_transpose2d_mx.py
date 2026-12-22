# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.quasar.conv_transpose2d with an MX (OCP microscaling) output dtype on Quasar.

The DRAM-input case is large enough to need DRAM slicing, whose L1 estimate runs the shared conv get_cb_info();
that must not reach the split-reader timing check, which has no MX output entries (#70258).
"""

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.mx_test_utils import (
    check,
    skip_unless_quasar,
)

# conv_transpose2d accumulates 9 taps x 256 input channels before the MX output rounding, so the floor sits below
# the per-format element-wise floors in mx_test_utils.
_PCC_FLOOR = {ttnn.mxfp8_e4m3: 0.99, ttnn.mxfp8_e5m2: 0.98}


@pytest.fixture(autouse=True)
def _quasar_only(device):
    skip_unless_quasar(device)


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("out_dtype", [ttnn.mxfp8_e4m3, ttnn.mxfp8_e5m2])
def test_conv_transpose2d_mx_output_dram_sliced(device, out_dtype):
    torch.manual_seed(0)
    batch, in_ch, out_ch, h, w = 1, 256, 256, 64, 64
    x = torch.randn(batch, in_ch, h, w, dtype=torch.bfloat16).float()
    weight = torch.randn(in_ch, out_ch, 3, 3, dtype=torch.bfloat16).float()
    golden = torch.nn.functional.conv_transpose2d(x, weight, stride=2, padding=1, output_padding=1)

    out, [out_h, out_w] = ttnn.experimental.quasar.conv_transpose2d(
        input_tensor=ttnn.from_torch(x.permute(0, 2, 3, 1).contiguous(), dtype=ttnn.bfloat16, device=device),
        weight_tensor=ttnn.from_torch(weight, dtype=ttnn.bfloat16),
        device=device,
        in_channels=in_ch,
        out_channels=out_ch,
        batch_size=batch,
        input_height=h,
        input_width=w,
        kernel_size=(3, 3),
        stride=(2, 2),
        padding=(1, 1),
        output_padding=(1, 1),
        dtype=out_dtype,
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
        return_output_dim=True,
    )
    assert out.dtype == out_dtype
    actual = ttnn.to_torch(ttnn.from_device(out)).reshape(batch, out_h, out_w, -1)[..., :out_ch].permute(0, 3, 1, 2)
    check(golden, actual, _PCC_FLOOR[out_dtype])

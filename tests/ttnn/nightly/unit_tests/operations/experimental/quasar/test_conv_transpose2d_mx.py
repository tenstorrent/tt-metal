# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.quasar.conv_transpose2d with an MX (OCP microscaling) output dtype on Quasar.

The DRAM-input case is large enough to need DRAM slicing, whose L1 estimate runs the shared conv get_cb_info();
that must not reach the split-reader timing check, which has no MX output entries (#70258).
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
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


# A middle height slice can need the whole input. It is still one of several slices, so its output width must be
# tile-rounded. The width 32 case is a control: its output width is already aligned.
@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
@pytest.mark.parametrize("input_width", [16, 32])
def test_conv_transpose2d_dram_slice_needs_whole_input(device, input_width):
    torch.manual_seed(0)
    x = torch.randn(1, 32, 3, input_width).to(torch.bfloat16)
    w = torch.randn(32, 32, 5, 5).to(torch.bfloat16)
    golden = torch.nn.functional.conv_transpose2d(x.float(), w.float(), padding=2)
    out, [out_h, out_w] = ttnn.experimental.quasar.conv_transpose2d(
        input_tensor=ttnn.from_torch(
            x.permute(0, 2, 3, 1).contiguous(),
            ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
        weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
        device=device,
        in_channels=32,
        out_channels=32,
        batch_size=1,
        input_height=3,
        input_width=input_width,
        kernel_size=(5, 5),
        stride=(1, 1),
        padding=(2, 2),
        output_padding=(0, 0),
        dilation=(1, 1),
        conv_config=ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16),
        dram_slice_config=ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=2),
        return_output_dim=True,
    )
    actual = ttnn.to_torch(out).float().reshape(1, out_h, out_w, 32).permute(0, 3, 1, 2)
    assert_with_pcc(golden, actual, 0.999)

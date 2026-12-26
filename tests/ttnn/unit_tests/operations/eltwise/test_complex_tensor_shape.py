# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _tensor(device, shape):
    return ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )


def test_complex_tensor_same_shape(device):
    c = ttnn.complex_tensor(_tensor(device, (1, 1, 32, 32)), _tensor(device, (1, 1, 32, 32)))
    assert len(c) == 2


def test_complex_tensor_rejects_mismatched_logical_shapes_same_padded_shape(device, expect_error):
    real = _tensor(device, (1, 1, 32, 50))
    imag = _tensor(device, (1, 1, 32, 60))
    assert list(real.padded_shape) == list(imag.padded_shape)
    with expect_error(RuntimeError, "identical real/imag shapes"):
        ttnn.complex_tensor(real, imag)


def test_complex_tensor_rejects_mismatched_shapes(device, expect_error):
    real = _tensor(device, (1, 1, 32, 32))
    imag = _tensor(device, (1, 1, 32, 64))
    with expect_error(RuntimeError, "identical real/imag shapes"):
        ttnn.complex_tensor(real, imag)

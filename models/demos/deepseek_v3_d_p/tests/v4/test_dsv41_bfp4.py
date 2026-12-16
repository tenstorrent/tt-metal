# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_bfp4 import reference_bfp4
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_bfp4 import bfp4_round_trip


@pytest.mark.parametrize("shape", [(3, 128), (2, 3, 5, 128), (2, 3, 512)], ids=["key", "query", "compressed"])
def test_bfp4_round_trip(device, shape: tuple[int, ...]) -> None:
    x = torch.randn(shape, generator=torch.Generator().manual_seed(41), dtype=torch.bfloat16)
    # Unit step, signed ties of both parities, and saturation to +/-7. Neighbours have distinct exponents.
    x[..., :16] = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.75] * 2)
    x[..., 8:16].neg_()
    x[..., 16:32] = 0
    x[..., 32:48] = x[..., :16] / 64
    out = bfp4_round_trip(ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT))
    assert out.layout == ttnn.TILE_LAYOUT
    assert_equal(reference_bfp4(x), ttnn.to_torch(out), name="nearest-even BFP4")

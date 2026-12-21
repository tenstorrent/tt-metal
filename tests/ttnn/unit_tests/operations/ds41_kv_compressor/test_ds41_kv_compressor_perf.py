# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf driver for the four perf-focus cells (feature_spec LOOSE_CASES with perf_focus): each case runs
the op 3 times (the first compiles); read DEVICE KERNEL DURATION from the --profile CSV (last calls)."""

import pytest
import torch
import ttnn

from ds41_kvc_reference import make_inputs, to_device
from ttnn.operations.ds41_kv_compressor import ds41_kv_compressor


@pytest.mark.parametrize(
    "rows,ratio,valid",
    [(640, 2, 320), (640, 1, 640), (1024, 2, 512), (1024, 1, 1024)],
    ids=["r2_640", "r1_640", "r2_1024", "r1_1024"],
)
def test_perf(device, rows, ratio, valid):
    torch.manual_seed(0)
    p, w, c, s = make_inputs(rows, ratio)
    tt = to_device(p, w, c, s, device)
    for _ in range(3):
        ds41_kv_compressor(*tt, valid=valid, eps=1e-6)
    ttnn.synchronize_device(device)

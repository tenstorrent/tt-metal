# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``softmax`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_softmax.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_utils.py:18 x2
    pytest.param(
        ["tt_utils.py:18"],
        (
            T(
                (160000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.875,
                high=3.921875,
                mean=0.03021,
                std=0.8814,
            ),
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_utils_18",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:18 x2
    pytest.param(
        ["tt_utils.py:18"],
        (
            T(
                (147456, 8),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.34375,
                high=2.46875,
                mean=0.02603,
                std=0.5367,
            ),
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_utils_18_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:167 x2
    pytest.param(
        ["tt_mha.py:167"],
        (
            T(
                (8, 300, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.21875,
                high=6.5625,
                mean=0.001862,
                std=0.9958,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_mha_167",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:18 x2
    pytest.param(
        ["tt_utils.py:18"],
        (
            T(
                (2400, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-3.078125,
                high=3.609375,
                mean=0.01937,
                std=0.8163,
            ),
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_utils_18_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:167 x2
    pytest.param(
        ["tt_mha.py:167"],
        (
            T(
                (8, 2000, 2000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-15.9375,
                high=12.75,
                mean=0.02169,
                std=1.973,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_mha_167_2",
    ),
    # models/experimental/vad/quasar/tt/tt_utils.py:18 x2
    pytest.param(
        ["tt_utils.py:18"],
        (
            T(
                (16000, 4),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.59375,
                high=5.0,
                mean=0.03903,
                std=0.9926,
            ),
        ),
        {"dim": -1, "memory_config": ttnn.DRAM_MEMORY_CONFIG},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_utils_18_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:167 x2
    pytest.param(
        ["tt_mha.py:167"],
        (
            T(
                (8, 1800, 1800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.96875,
                high=6.375,
                mean=0.227,
                std=1.14,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_mha_167_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:167 x2
    pytest.param(
        ["tt_mha.py:167"],
        (
            T(
                (14400, 1, 101),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-998244352.0,
                high=2.4375,
                mean=-912900000.0,
                std=279100000.0,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_mha_167_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:167 x2
    pytest.param(
        ["tt_mha.py:167"],
        (
            T(
                (8, 1, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.466796875,
                high=0.89453125,
                mean=0.1087,
                std=0.2668,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_mha_167_5",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:167 x2
    pytest.param(
        ["tt_mha.py:167"],
        (
            T(
                (8, 1, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.21875,
                high=0.76171875,
                mean=-0.212,
                std=0.4143,
            ),
        ),
        {"dim": -1},
        "KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels",
        id="tt_mha_167_6",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_softmax(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "softmax" in HOST_OPS or all(f"softmax@{site}" in HOST_OPS for site in sites):
        pytest.skip("softmax or all its call sites are in VAD_HOST_OPS")
    check_call("softmax", device, args, kwargs, device_error)

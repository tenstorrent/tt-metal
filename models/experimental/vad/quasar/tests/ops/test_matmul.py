# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``matmul`` call of VAD (VAD-Tiny, VAD_NUM_LAYERS=1, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/vad/quasar/tests/ops/test_matmul.py
"""

import pytest

import ttnn
from models.experimental.vad.quasar.tests.ops.op_check import T, check_call
from models.experimental.vad.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/vad/quasar/tt/tt_point_sampling.py:158 x2
    pytest.param(
        ["tt_point_sampling.py:158"],
        (
            T((1, 6, 400, 200), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
            T((200, 100), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, ttnn.DRAM_MEMORY_CONFIG, choices=[0.0, 1.0]),
        ),
        {},
        None,
        id="tt_point_sampling_158",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:155 x2
    pytest.param(
        ["tt_mha.py:155"],
        (
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.75,
                high=0.75,
                mean=0.001193,
                std=0.1761,
            ),
            T(
                (8, 32, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.1875,
                high=4.28125,
                mean=0.0003881,
                std=1.002,
            ),
        ),
        {},
        None,
        id="tt_mha_155",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:169 x2
    pytest.param(
        ["tt_mha.py:169"],
        (
            T(
                (8, 300, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=7.092952728271484e-06,
                high=0.515625,
                mean=0.003333,
                std=0.004424,
            ),
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.90625,
                high=3.25,
                mean=0.00535,
                std=0.7063,
            ),
        ),
        {},
        None,
        id="tt_mha_169",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:155 x2
    pytest.param(
        ["tt_mha.py:155"],
        (
            T(
                (8, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.171875,
                high=1.2734375,
                mean=-0.00151,
                std=0.2473,
            ),
            T(
                (8, 32, 2000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-6.6875,
                high=6.8125,
                mean=-0.01961,
                std=1.416,
            ),
        ),
        {},
        None,
        id="tt_mha_155_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:169 x2
    pytest.param(
        ["tt_mha.py:169"],
        (
            T(
                (8, 2000, 2000),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=1.5916157281026244e-12,
                high=0.4765625,
                mean=0.0005,
                std=0.002151,
            ),
            T(
                (8, 2000, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.90625,
                high=4.625,
                mean=-0.02163,
                std=1.007,
            ),
        ),
        {},
        None,
        id="tt_mha_169_2",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:155 x2
    pytest.param(
        ["tt_mha.py:155"],
        (
            T(
                (8, 1800, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.86328125,
                high=0.75,
                mean=-0.008957,
                std=0.1893,
            ),
            T(
                (8, 32, 1800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-5.25,
                high=5.375,
                mean=0.01316,
                std=1.075,
            ),
        ),
        {},
        None,
        id="tt_mha_155_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:169 x2
    pytest.param(
        ["tt_mha.py:169"],
        (
            T(
                (8, 1800, 1800),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=2.4400651454925537e-07,
                high=0.08642578125,
                mean=0.0005556,
                std=0.0006794,
            ),
            T(
                (8, 1800, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-4.53125,
                high=4.1875,
                mean=-0.0007686,
                std=0.9994,
            ),
        ),
        {},
        None,
        id="tt_mha_169_3",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:155 x2
    pytest.param(
        ["tt_mha.py:155"],
        (
            T(
                (14400, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.6015625,
                high=0.578125,
                mean=-0.001674,
                std=0.1367,
            ),
            T(
                (14400, 32, 101),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.96875,
                high=3.046875,
                mean=-0.05864,
                std=0.7288,
            ),
        ),
        {"core_grid": ttnn.CoreGrid(x=2, y=1)},
        None,
        id="tt_mha_155_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:169 x2
    pytest.param(
        ["tt_mha.py:169"],
        (
            T(
                (14400, 1, 101),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.0,
                high=1.0,
                mean=0.009901,
                std=0.0662,
            ),
            T(
                (14400, 101, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.375,
                high=1.7578125,
                mean=0.003163,
                std=0.5565,
            ),
        ),
        {"core_grid": ttnn.CoreGrid(x=2, y=1)},
        None,
        id="tt_mha_169_4",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:155 x2
    pytest.param(
        ["tt_mha.py:155"],
        (
            T(
                (8, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.392578125,
                high=0.380859375,
                mean=0.007993,
                std=0.1256,
            ),
            T(
                (8, 32, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.953125,
                high=1.7890625,
                mean=-0.04143,
                std=0.5151,
            ),
        ),
        {},
        None,
        id="tt_mha_155_5",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:169 x2
    pytest.param(
        ["tt_mha.py:169"],
        (
            T(
                (8, 1, 300),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.001983642578125,
                high=0.004974365234375,
                mean=0.003333,
                std=0.0004335,
            ),
            T(
                (8, 300, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-1.265625,
                high=1.0703125,
                mean=-0.03989,
                std=0.3027,
            ),
        ),
        {},
        None,
        id="tt_mha_169_5",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:155 x2
    pytest.param(
        ["tt_mha.py:155"],
        (
            T(
                (8, 1, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-0.419921875,
                high=0.498046875,
                mean=0.007261,
                std=0.1391,
            ),
            T(
                (8, 32, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.046875,
                high=2.34375,
                mean=-0.0006279,
                std=0.6299,
            ),
        ),
        {},
        None,
        id="tt_mha_155_6",
    ),
    # models/experimental/vad/quasar/tt/tt_mha.py:169 x2
    pytest.param(
        ["tt_mha.py:169"],
        (
            T(
                (8, 1, 100),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=0.00592041015625,
                high=0.017822265625,
                mean=0.01,
                std=0.001418,
            ),
            T(
                (8, 100, 32),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                ttnn.DRAM_MEMORY_CONFIG,
                low=-2.265625,
                high=1.953125,
                mean=-0.03621,
                std=0.6363,
            ),
        ),
        {},
        None,
        id="tt_mha_169_6",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 20 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_matmul(device, sites, args, kwargs, device_error):
    # A call with a site not in VAD_HOST_OPS still runs on the device in the model.
    if "matmul" in HOST_OPS or all(f"matmul@{site}" in HOST_OPS for site in sites):
        pytest.skip("matmul or all its call sites are in VAD_HOST_OPS")
    check_call("matmul", device, args, kwargs, device_error)

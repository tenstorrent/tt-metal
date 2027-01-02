# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Every distinct ``to_device`` call of BEVFormer (base, 1 layer, 2 cores), alone: the device op against the host op
of tt_host_fallback, from inputs with the model's specs and value ranges. A case with a device error
raised it on the device in the recorded run, a Quasar gap: the same error is an xfail, any other a
failure. Written by generate_op_tests.py; regenerate, do not edit.

    pytest models/experimental/bevformer/quasar/tests/ops/test_to_device.py
"""

import pytest

import ttnn
from models.experimental.bevformer.quasar.tests.ops.op_check import DEVICE, T, check_call
from models.experimental.bevformer.quasar.tt.tt_host_fallback import HOST_OPS

CALLS = [
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (64, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.78125,
                high=0.859375,
                mean=-0.001687,
                std=0.2011,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:454 x2
    pytest.param(
        ["tt_common.py:454"],
        (
            T(
                (1, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.283203125,
                high=0.388671875,
                mean=0.006605,
                std=0.1509,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_454",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x3
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (64, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.1259765625,
                high=0.11376953125,
                mean=9.357e-05,
                std=0.01876,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:454 x8, models/experimental/bevformer/quasar/tt/tt_modulated_deform_conv.py:61 x2
    pytest.param(
        ["tt_common.py:454", "tt_modulated_deform_conv.py:61"],
        (
            T(
                (1, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.328125,
                high=0.2470703125,
                mean=-0.004233,
                std=0.1011,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_454_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (256, 64),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-1.0625,
                high=1.0625,
                mean=-0.0001299,
                std=0.192,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (256, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.76171875,
                high=0.77734375,
                mean=-0.00108,
                std=0.1351,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:454 x2
    pytest.param(
        ["tt_common.py:454"],
        (
            T(
                (1, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.48046875,
                high=0.337890625,
                mean=-0.004082,
                std=0.149,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_454_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x2
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (128, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.07177734375,
                high=0.08740234375,
                mean=1.519e-05,
                std=0.01378,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:454 x5, models/experimental/bevformer/quasar/tt/tt_modulated_deform_conv.py:61 x2
    pytest.param(
        ["tt_common.py:454", "tt_modulated_deform_conv.py:61"],
        (
            T(
                (1, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.31640625,
                high=0.291015625,
                mean=0.004064,
                std=0.1008,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_454_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (256, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.50390625,
                high=0.44921875,
                mean=3.845e-05,
                std=0.06847,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (512, 128),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.875,
                high=0.81640625,
                mean=6.065e-06,
                std=0.1329,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_7",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x2
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (512, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.74609375,
                high=0.64453125,
                mean=-0.0004552,
                std=0.09691,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_8",
    ),
    # models/experimental/bevformer/quasar/tt/tt_modulated_deform_conv.py:60 x2
    pytest.param(
        ["tt_modulated_deform_conv.py:60"],
        (
            T(
                (2304, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.228515625,
                high=0.2451171875,
                mean=2.881e-05,
                std=0.03279,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_modulated_deform_conv_60",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x2
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (256, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.057861328125,
                high=0.06005859375,
                mean=-5.278e-06,
                std=0.009766,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_9",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:454 x3
    pytest.param(
        ["tt_common.py:454"],
        (
            T(
                (1, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.34765625,
                high=0.314453125,
                mean=-0.002364,
                std=0.1014,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_454_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (512, 1024),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.310546875,
                high=0.3203125,
                mean=-6.131e-05,
                std=0.0485,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_10",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x2
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (1024, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.71484375,
                high=0.546875,
                mean=0.0001034,
                std=0.09527,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_11",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (1024, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.4375,
                high=0.443359375,
                mean=0.0001223,
                std=0.06851,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_12",
    ),
    # models/experimental/bevformer/quasar/tt/tt_modulated_deform_conv.py:60 x2
    pytest.param(
        ["tt_modulated_deform_conv.py:60"],
        (
            T(
                (4608, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.1826171875,
                high=0.16015625,
                mean=8.923e-06,
                std=0.02278,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_modulated_deform_conv_60_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x2
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (512, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.046875,
                high=0.047119140625,
                mean=-1.223e-06,
                std=0.006829,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_13",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:454 x3
    pytest.param(
        ["tt_common.py:454"],
        (
            T(
                (1, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.380859375,
                high=0.416015625,
                mean=-0.001537,
                std=0.1002,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_454_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (1024, 2048),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.244140625,
                high=0.2265625,
                mean=-2.695e-06,
                std=0.03409,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_14",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (2048, 512),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.49609375,
                high=0.478515625,
                mean=-0.0001021,
                std=0.06725,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_15",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:453 x1
    pytest.param(
        ["tt_common.py:453"],
        (
            T(
                (2048, 256),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-0.412109375,
                high=0.390625,
                mean=-6.524e-05,
                std=0.08836,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_453_16",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:60 x1
    pytest.param(
        ["tt_common.py:60"],
        (
            T((1, 1, 1, 10), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, None, choices=[0.0, 1.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_60",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:60 x1
    pytest.param(
        ["tt_common.py:60"],
        (
            T((1, 1), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, None, choices=[0.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_60_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:60 x1
    pytest.param(
        ["tt_common.py:60"],
        (
            T((32, 64), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, None, choices=[0.0, 1.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_60_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:60 x2
    pytest.param(
        ["tt_common.py:60"],
        (
            T((1, 1, 32), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, None, choices=[0.0, 1.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_60_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:60 x1
    pytest.param(
        ["tt_common.py:60"],
        (
            T(
                (1, 32, 1, 1),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                None,
                low=1.0,
                high=32.0,
                mean=16.5,
                std=9.381,
                integral=True,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_60_5",
    ),
    # models/experimental/bevformer/quasar/tt/tt_common.py:60 x1
    pytest.param(
        ["tt_common.py:60"],
        (
            T((1, 1, 320, 320), ttnn.DataType.FLOAT32, ttnn.Layout.TILE, None, choices=[0.0, 1.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_common_60_6",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:156 x1
    pytest.param(
        ["tt_perception_transformer.py:156"],
        (
            T(
                (1, 6, 9, 256),
                ttnn.DataType.FLOAT32,
                ttnn.Layout.TILE,
                None,
                low=-1469.2177734375,
                high=1600.0,
                mean=70.25,
                std=629.5,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_perception_transformer_156",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:156 x1
    pytest.param(
        ["tt_perception_transformer.py:156"],
        (
            T(
                (1, 1, 18),
                ttnn.DataType.BFLOAT16,
                ttnn.Layout.TILE,
                None,
                low=-1.59375,
                high=1.484375,
                mean=-0.1571,
                std=0.7007,
            ),
            DEVICE,
        ),
        {},
        None,
        id="tt_perception_transformer_156_2",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:156 x1
    pytest.param(
        ["tt_perception_transformer.py:156"],
        (
            T((1, 1, 1, 2), ttnn.DataType.FLOAT32, ttnn.Layout.ROW_MAJOR, None, choices=[0.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_perception_transformer_156_3",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:156 x1
    pytest.param(
        ["tt_perception_transformer.py:156"],
        (
            T((1, 1, 1, 40000), ttnn.DataType.INT32, ttnn.Layout.ROW_MAJOR, None, low=0, high=39999, unique=True),
            DEVICE,
        ),
        {},
        None,
        id="tt_perception_transformer_156_4",
    ),
    # models/experimental/bevformer/quasar/tt/tt_perception_transformer.py:156 x1
    pytest.param(
        ["tt_perception_transformer.py:156"],
        (
            T((1, 40000, 1), ttnn.DataType.BFLOAT16, ttnn.Layout.TILE, None, choices=[1.0]),
            DEVICE,
        ),
        {},
        None,
        id="tt_perception_transformer_156_5",
    ),
]


@pytest.mark.parametrize("device_params", [{"l1_small_size": 32 * 1024}], indirect=True)
@pytest.mark.parametrize("sites, args, kwargs, device_error", CALLS)
def test_to_device(device, sites, args, kwargs, device_error):
    # A call with a site not in BEVFORMER_HOST_OPS still runs on the device in the model.
    if "to_device" in HOST_OPS or all(f"to_device@{site}" in HOST_OPS for site in sites):
        pytest.skip("to_device or all its call sites are in BEVFORMER_HOST_OPS")
    check_call("to_device", device, args, kwargs, device_error)

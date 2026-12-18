# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""is_unpacker_format_conversion_supported_fp32_acc must reject Src conversions that hang or corrupt SrcA.

The kernel LLK_ASSERTs the check's answer for each (L1 format, unpack dst format) pair on-device.
A wrong answer fails the assert, which surfaces here as a test failure.
"""

from conftest import skip_for_coverage, skip_for_quasar, skip_for_wormhole
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from helpers.param_config import input_output_formats, parametrize
from helpers.test_config import TestConfig

pytestmark = [skip_for_coverage, skip_for_wormhole, skip_for_quasar]


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    dest_acc=[DestAccumulation.Yes],
)
def test_unpack_format_conversion_check(formats, dest_acc):
    TestConfig(
        "sources/unpack_format_conversion_check_test.cpp",
        formats,
        dest_acc=dest_acc,
    ).run()

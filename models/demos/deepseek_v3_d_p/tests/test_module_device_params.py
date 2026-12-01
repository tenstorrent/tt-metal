# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the device settings a use_module_device marker gives a module's shared mesh (_reuse.module_device_params)."""

import pytest

from models.demos.deepseek_v3_d_p.tests._reuse import module_device_params

SETTINGS = {"trace_region_size": 0, "l1_small_size": 16384}


@pytest.mark.parametrize(
    "marker, expected",
    [
        (pytest.mark.use_module_device, {}),
        (pytest.mark.use_module_device(SETTINGS), SETTINGS),
        (pytest.mark.use_module_device(device_params=SETTINGS), SETTINGS),
    ],
    ids=["bare", "positional", "device_params"],
)
def test_module_device_params_reads_the_marker(marker, expected):
    params = module_device_params(marker.mark)
    assert params == expected
    params["changed"] = True  # a copy: the marker's dict stays as written
    assert "changed" not in SETTINGS


def test_module_device_params_rejects_unexpected_keyword(expect_error):
    with expect_error(ValueError, r"unexpected keyword argument\(s\): \['device_param'\]"):
        module_device_params(pytest.mark.use_module_device(device_param=SETTINGS).mark)

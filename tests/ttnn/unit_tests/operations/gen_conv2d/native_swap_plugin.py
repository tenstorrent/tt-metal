# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin (not a test module): run tt-metal's own conv2d tests with gen_conv2d IN PLACE of ttnn.conv2d.

    scripts/run_safe_pytest.sh -p tests.ttnn.unit_tests.operations.gen_conv2d.native_swap_plugin \\
        tests/ttnn/unit_tests/operations/conv/test_conv2d.py

`ttnn.conv2d = gen_conv2d`, no translation: the tests call the native signature; ttnn.prepare_conv_weights /
prepare_conv_bias stay native, as models use them.
"""


def pytest_configure(config):
    import ttnn

    from ttnn.operations.gen_conv2d import gen_conv2d

    ttnn.conv2d = gen_conv2d


def pytest_report_header(config):
    import ttnn

    return f"native_swap_plugin: ttnn.conv2d = {ttnn.conv2d.__module__}.{ttnn.conv2d.__name__}"

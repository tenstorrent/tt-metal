# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin (not a test module): run tt-metal's own avg-pool tests with gen_avg_pool2d IN PLACE of the native ops.

    scripts/run_safe_pytest.sh -p tests.ttnn.unit_tests.operations.gen_avg_pool2d.native_swap_plugin \\
        tests/ttnn/unit_tests/operations/pool/test_avgpool2d.py

ttnn.avg_pool2d, ttnn.global_avg_pool2d and ttnn.adaptive_avg_pool2d become the gen_ entries, no translation:
the tests call the native signatures. Max-pool entries stay native.
"""


def pytest_configure(config):
    import ttnn

    from ttnn.operations.gen_avg_pool2d import gen_adaptive_avg_pool2d, gen_avg_pool2d, gen_global_avg_pool2d

    ttnn.avg_pool2d = gen_avg_pool2d
    ttnn.global_avg_pool2d = gen_global_avg_pool2d
    ttnn.adaptive_avg_pool2d = gen_adaptive_avg_pool2d


def pytest_report_header(config):
    import ttnn

    names = ("avg_pool2d", "global_avg_pool2d", "adaptive_avg_pool2d")
    return "native_swap_plugin: " + ", ".join(f"ttnn.{n} = {getattr(ttnn, n).__module__}.{getattr(ttnn, n).__name__}" for n in names)

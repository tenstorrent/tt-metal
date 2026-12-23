# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Local conftest for the generated tier-1 single-device op tests.

Registers the ``emulator`` marker only. Which cases carry it is decided when the cases are parametrized
(``graph_case.case_params`` -> ``graph_case.fits_emulator``), from the case data: single device, small
inputs, every core the record names inside the 2-node emulator's 2x1 grid. The ``ttnn_mesh_device``
fixture is the shared one in ``models/experimental/ops/quasar/tests/conftest.py``.

    pytest models/experimental/ops/quasar/tests/tier1_ops/single_device -m emulator
"""


from fnmatch import fnmatch
from pathlib import Path

import pytest

# CI runs this suite as two sanity jobs, ``-m tier1_compile_group_1`` and ``-m "not tier1_compile_group_1"``. Each job
# starts with an empty kernel cache, so a kernel that tests in both jobs use is compiled twice. These file patterns
# keep op families that share kernels (matmul/attention/conv, the binary eltwise ops, the tilize and layout ops) in
# one job: of the 1758 kernels the suite builds, about 96 are needed by both jobs, and the two jobs take about the same
# time. A new test file goes to the second job unless it matches a pattern here.
_COMPILE_GROUP_1 = (
    "test_*attention*",
    "test_*matmul*",
    "test_*tilize*",
    "test_add*",
    "test_bitwise*",
    "test_conv1d*",
    "test_conv2d*",
    "test_linear*",
    "test_multiply*",
    "test_slice*",
    "test_subtract*",
    "test_to*",
)

_SUITE_DIR = Path(__file__).resolve().parent


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "emulator: tier-1 op case that fits the 2-node Quasar emulator (single device, small, 2x1 grid)",
    )
    config.addinivalue_line(
        "markers",
        "tier1_compile_group_1: tier-1 case in the first of the two CI jobs (see _COMPILE_GROUP_1)",
    )


def pytest_collection_modifyitems(config, items):
    # The hook sees the whole session's items; mark only this suite's own tests.
    for item in items:
        path = Path(str(item.fspath)).resolve()
        if path.parent == _SUITE_DIR and any(fnmatch(path.name, p) for p in _COMPILE_GROUP_1):
            item.add_marker(pytest.mark.tier1_compile_group_1)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.tests import _reuse

if _reuse.reuse_enabled():
    # DS_PREFILL_REUSE_MODEL=1: the mesh tests here share one open mesh per process (see _reuse).
    from models.demos.deepseek_v3_d_p.tests._reuse import (  # noqa: F401  registered by pytest from this conftest
        mesh_device,
        pytest_runtest_makereport,
        pytest_runtest_teardown,
        pytest_sessionfinish,
    )


@pytest.fixture
def isolated_program_cache(device):
    # Setup: give the test an enabled, empty program cache.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()

    # Yield control to pytest to execute the test.
    yield

    # Teardown: remove programs created by the test and restore the enabled, empty state.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()


@pytest.fixture
def zero_actual_start(device):
    from tests.ttnn.unit_tests.operations.experimental.kda.kda_test_utils import make_actual_start

    return make_actual_start(device, 0)

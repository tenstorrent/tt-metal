# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items):
    """test_dump (test_g50.py: what a launch that did not end left in L1) runs after everything else of the job,
    whatever order the parametrized device fixtures put the tests in."""
    last = [item for item in items if item.name.startswith("test_dump")]
    if last:
        items[:] = [item for item in items if not item.name.startswith("test_dump")] + last

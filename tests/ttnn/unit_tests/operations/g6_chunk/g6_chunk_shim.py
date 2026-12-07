# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: switch ttnn.chunk to g6_chunk (no fallback) and count refusals.

    scripts/run_safe_pytest.sh -p tests.ttnn.unit_tests.operations.g6_chunk.g6_chunk_shim <ttnn test>

Every ttnn.chunk call of the run is answered by g6_chunk; a call g6_chunk refuses with a
support refusal (NotImplementedError) is counted and fails the session.
"""

import pytest
import ttnn

from ttnn.operations.g6_chunk import g6_chunk

CALLS = {"answered": 0, "refused": 0}


def _shim(input_tensor, chunks, dim, *args, **kwargs):
    try:
        out = g6_chunk(input_tensor, chunks, dim, *args, **kwargs)
    except NotImplementedError:
        CALLS["refused"] += 1
        raise
    CALLS["answered"] += 1
    return out


def pytest_configure(config):
    ttnn.chunk = _shim


def pytest_sessionfinish(session, exitstatus):
    print(f"\nG6_CHUNK_SHIM: answered={CALLS['answered']} refused={CALLS['refused']}")
    if CALLS["refused"]:
        session.exitstatus = 1

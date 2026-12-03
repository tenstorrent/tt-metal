# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: route ttnn.embedding to g6_embedding and count the calls (Refinement 4, Done-when 4).

    scripts/run_safe_pytest.sh --run-all -p tests.ttnn.unit_tests.operations.g6_embedding.ttnn_embedding_shim \
        tests/ttnn/unit_tests/operations/data_movement/test_embedding.py

There is no fallback: every call is answered by g6_embedding or raises. A call that raises is counted as a
refusal and printed with its error; the ones ttnn's tests expect (zero shard shape, a DRAM-sharded ROW_MAJOR
result, a one-row BINARY table) are refusals ttnn makes too.
"""

import ttnn

from ttnn.operations.g6_embedding import g6_embedding

COUNTS = {"answered": 0, "raised": 0}
RAISED = []


def _shim(*args, **kwargs):
    try:
        out = g6_embedding(*args, **kwargs)
    except Exception as exc:
        COUNTS["raised"] += 1
        RAISED.append(f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}")
        raise
    COUNTS["answered"] += 1
    return out


def pytest_configure(config):
    ttnn.embedding = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_EMBEDDING_SHIM answered={COUNTS['answered']} raised={COUNTS['raised']}")
    for line in RAISED:
        terminalreporter.write_line(f"G6_EMBEDDING_SHIM raised: {line}")

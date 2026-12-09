# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_mm pre-migration suite.

Every test in this directory runs on the one-chip ``device`` fixture of the root conftest, opened once per module
(``use_module_device``) with a trace region: ``test_aten_mm_output_tensor.py`` captures and replays a traced call.
The program cache therefore lives as long as the module; the cache tests clear it before they count entries.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# A traced aten_mm call is one program dispatch (a few KiB of commands); 8 MiB leaves ample room on every chip.
TRACE_REGION_BYTES = 8 << 20

_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items):
    # The hook sees every collected item of the session: mark only this directory's tests.
    for item in items:
        if _HERE in Path(str(item.fspath)).resolve().parents:
            item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES}))

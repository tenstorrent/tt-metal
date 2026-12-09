# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device setup of the aten_mm pre-migration suite.

Every module in this directory uses the root conftest's one-chip ``device`` fixture, module-scoped (the
``use_module_device`` marker, put on each module node here, since the module-scoped device reads its parameters from
the module) and opened with a trace region: ``test_aten_mm_output_tensor.py`` replays a captured call. Tests that
count program-cache entries start from an empty cache (``aten_mm_cases.fresh_program_cache``), so the shared device
does not carry cache state between them.
"""

from pathlib import Path

import pytest

TRACE_REGION_SIZE = 16 * 1024 * 1024

_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    marked = set()
    for item in items:
        if _HERE not in Path(str(item.path)).resolve().parents:
            continue
        module = item.getparent(pytest.Module)
        if module is None or id(module) in marked:
            continue
        marked.add(id(module))
        module.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))

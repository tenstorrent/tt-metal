# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device setup for the aten_typecast pre-migration suite.

Every test here runs on the root conftest's one-chip ``device`` fixture, opened once per module with a trace region
(test_aten_typecast_output_tensor.py replays a captured call, which needs one).

How: the op directory's conftest.py marks every collected item ``use_module_device`` with no parameters, and the
root's module-scoped device reads its parameters from the closest ``use_module_device`` marker of the *module*. So
this hook gives each module of this directory its own ``use_module_device({"trace_region_size": ...})``, and keeps the
item-level marker in place in case the parent's hook ever goes away. Do not define a local ``device`` fixture.
"""

from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

# Bytes. One traced aten_typecast call is a single program (a few KB of dispatch commands even on the full grid);
# 2 MiB leaves ample room and costs nothing noticeable of DRAM.
TRACE_REGION_SIZE = 2 << 20


def pytest_collection_modifyitems(items):
    marked = set()
    for item in items:
        if Path(str(item.fspath)).resolve().parent != HERE:
            continue
        item.add_marker(pytest.mark.use_module_device)
        module = item.getparent(pytest.Module)
        if module is not None and module.nodeid not in marked:
            marked.add(module.nodeid)
            module.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}), append=False)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin: keep only the test ids listed (one per line) in the file named by $GEN_CONV2D_IDS.

Test ids with spaces cannot be passed on the run_safe_pytest.sh command line; pass the test files and
    GEN_CONV2D_IDS=ids.txt scripts/run_safe_pytest.sh -p tests.ttnn.unit_tests.operations.gen_conv2d.select_ids_plugin <files>
"""
import os


def pytest_collection_modifyitems(config, items):
    path = os.environ.get("GEN_CONV2D_IDS")
    if not path:
        return
    want = {line.strip() for line in open(path) if line.strip()}
    keep = [it for it in items if it.nodeid in want]
    drop = [it for it in items if it.nodeid not in want]
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep

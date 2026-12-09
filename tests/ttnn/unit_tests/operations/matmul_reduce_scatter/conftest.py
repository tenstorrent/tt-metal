# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Open the device once per module for this op's unit tests.

Applies @pytest.mark.use_module_device to every collected test; the root
`device` fixture is function-scoped and the marker switches it to module scope.
Do not define a local `device` fixture here — it shadows the root one and
disables the marker.
"""
import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.use_module_device)
    # The precision baseline holds a module-scoped fabric mesh; run it before the acceptance file, whose session-scoped
    # mesh stays open to the end of the session (two meshes on one cluster cannot be open together).
    items.sort(key=lambda item: 0 if "precision_baseline" in item.nodeid else 1)

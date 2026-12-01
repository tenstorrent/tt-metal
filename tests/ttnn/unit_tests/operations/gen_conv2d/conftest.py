# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Open the device once per module for this op's unit tests.

Applies @pytest.mark.use_module_device to every collected test that does not carry
its own (a module may set `pytestmark = pytest.mark.use_module_device({...})` for
device params, e.g. the native-parity test's l1_small_size); the root `device`
fixture is function-scoped and the marker switches it to module scope.
Do not define a local `device` fixture here — it shadows the root one and
disables the marker. A test parametrized over `device_params` (indirect) opens its own device per
test instead (different l1_small_size per case) and is left unmarked.
"""
import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is not None and "device_params" in callspec.params:
            continue
        if item.get_closest_marker("use_module_device") is None:
            item.add_marker(pytest.mark.use_module_device)

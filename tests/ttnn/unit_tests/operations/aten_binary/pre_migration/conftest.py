# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_binary pre-migration suite.

aten_binary runs on one chip. Every test in this directory except the host-perf spec opens the root conftest's
``device`` once per module, with a trace region: ``test_aten_binary_output_tensor.py`` replays a traced call, and its
``DEVICE_FIXTURE`` stays the one-chip ``device``. The host-perf spec keeps the plain function-scoped ``device`` (its
harness clears and checks the program cache itself).

The module-scoped device shares its program cache across tests, so every cache assertion goes through
``program_cache``: it enables and clears the cache first and measures entries around the operation only.
"""

from pathlib import Path

import pytest

# Bytes of DRAM for captured traces. A traced aten_binary call is one program dispatch (a few KB of commands); 1 MiB
# leaves room for every call of the output-tensor file's inputs().
TRACE_REGION_SIZE = 1 << 20

_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items):
    for item in items:
        path = Path(str(item.fspath)).resolve()
        if path.parent != _HERE or path.name.endswith("_host_perf.py"):
            continue
        item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))


class ProgramCache:
    """Program-cache entries of one device, measured around the selected operation only (never around tensor
    creation or readback)."""

    def __init__(self, device):
        self.device = device

    def entries(self):
        return self.device.num_program_cache_entries()

    def delta(self, fn, *args, **kwargs):
        """``(result, new entries)`` of one call."""
        before = self.entries()
        result = fn(*args, **kwargs)
        return result, self.entries() - before


@pytest.fixture
def program_cache(device):
    """The device's program cache, enabled and empty: a known starting state for cache sequences."""
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0, "clear_program_cache left entries behind"
    yield ProgramCache(device)

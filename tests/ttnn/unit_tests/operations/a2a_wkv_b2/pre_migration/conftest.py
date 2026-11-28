# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the a2a_wkv_b2 pre-migration suite.

The mesh comes from the root conftest's ``mesh_device`` (parametrized per test module with the golden
feature spec's mesh shape and fabric). Do not define a local ``device``/``mesh_device`` here.
"""

from __future__ import annotations

import pytest


class ProgramCache:
    """Program-cache bookkeeping on the mesh: starts empty and enabled; ``delta(fn)`` measures one call."""

    def __init__(self, mesh_device):
        self.mesh_device = mesh_device
        mesh_device.enable_program_cache()
        mesh_device.clear_program_cache()
        assert mesh_device.num_program_cache_entries() == 0, "program cache did not clear"

    def entries(self):
        return self.mesh_device.num_program_cache_entries()

    def call(self, fn, *args, **kwargs):
        """Run ``fn`` and return (result, number of program-cache entries it added)."""
        before = self.entries()
        out = fn(*args, **kwargs)
        return out, self.entries() - before


@pytest.fixture
def program_cache(mesh_device):
    return ProgramCache(mesh_device)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bundle the forced collection in models/conftest.py for host-only tests."""

import gc

import pytest


@pytest.fixture(scope="module", autouse=True)
def ensure_gc():
    # These tests own no device buffers. Leave Python's normal GC running between cases.
    gc.collect()

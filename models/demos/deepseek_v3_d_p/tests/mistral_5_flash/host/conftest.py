# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bundle the forced collection in models/conftest.py for host-only tests."""

import gc
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config


@pytest.fixture(scope="module", autouse=True)
def ensure_gc():
    # These tests own no device buffers. Leave Python's normal GC running between cases.
    gc.collect()


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / "fixtures")

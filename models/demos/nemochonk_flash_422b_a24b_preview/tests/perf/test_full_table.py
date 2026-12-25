# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure full-depth address table creation without opening a Galaxy."""

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.tests.host.test_migration import verify_table
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import DEPTH


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("width", [1, 4])
def test_16_users(tmp_path, width):
    # F4 reserves one physical scratch slot but exports exactly 16 users.
    records = verify_table(tmp_path, users=16, depth=DEPTH, width=width)
    assert sum(r["entries"] for r in records) == 12_915_712
    assert all(r["owners"] == 16 for r in records)

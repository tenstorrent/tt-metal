# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure full-depth address table creation without opening a Galaxy."""

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.tests.host.test_migration import verify_table
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import DEPTH


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("width", [1, 4])
def test_all_slots(tmp_path, width):
    # The private F4 scratch is never exported.
    records = verify_table(tmp_path, users=FlashConfig.MAX_USERS, depth=DEPTH, width=width)
    assert sum(r["entries"] for r in records) == 807_232 * FlashConfig.MAX_USERS
    assert all(r["owners"] == 16 for r in records)

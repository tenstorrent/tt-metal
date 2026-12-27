# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure full-depth address table creation without opening a Galaxy."""

import pytest

from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layer_state import verify_table
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import DEPTH


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("width", [1, 4])
def test_all_slots(tmp_path, width):
    # The private F4 scratch is never exported.
    _, records = verify_table(tmp_path, users=FlashConfig.MAX_USERS, depth=DEPTH, width=width)
    assert sum(r["entries"] for r in records) == 807_232 * FlashConfig.MAX_USERS
    assert all(r["owners"] == 16 for r in records)

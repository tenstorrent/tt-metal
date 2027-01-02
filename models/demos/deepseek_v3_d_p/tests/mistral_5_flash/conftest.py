# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Small checkpoint-independent Flash geometry."""

import pytest

from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import fixture_config


@pytest.fixture(scope="module")
def cfg():
    return fixture_config()

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Small checkpoint-independent Flash geometry."""

from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path(__file__).resolve().parent / "fixtures")

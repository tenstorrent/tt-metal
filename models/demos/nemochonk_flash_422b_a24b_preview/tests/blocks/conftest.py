# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Use the same topology selection and hardware guards as the donor blocks."""

import os
from functools import cache

import pytest

from models.demos.deepseek_v3_d_p.tests.conftest import (
    pytest_addoption,
    pytest_collection_modifyitems,
    pytest_configure,
)

__all__ = ["pytest_addoption", "pytest_configure", "pytest_collection_modifyitems"]


@pytest.fixture(scope="module")
def layer_reference(request):
    """Reuse checkpoint weights across the cases in this module. Each case owns its reference state."""
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference

    @cache
    def load(*layers):
        ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=layers)
        request.addfinalizer(ref.ckpt.close)
        return ref

    return load

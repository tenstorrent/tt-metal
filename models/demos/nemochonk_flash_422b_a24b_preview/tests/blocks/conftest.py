# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Use the same topology selection and hardware guards as the donor blocks."""

from models.demos.deepseek_v3_d_p.tests.conftest import (
    pytest_addoption,
    pytest_collection_modifyitems,
    pytest_configure,
)

__all__ = ["pytest_addoption", "pytest_configure", "pytest_collection_modifyitems"]

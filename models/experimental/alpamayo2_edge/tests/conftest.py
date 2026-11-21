# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

from models.common.utility_functions import is_blackhole


@pytest.fixture(autouse=True)
def blackhole_only():
    """The tower's block sizes are measured on a Blackhole P100."""
    if not is_blackhole():
        pytest.skip("Alpamayo 2 Edge vision tower runs on Blackhole only")

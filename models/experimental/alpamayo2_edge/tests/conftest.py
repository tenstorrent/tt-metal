# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

from models.common.utility_functions import is_blackhole


@pytest.fixture(autouse=True)
def blackhole_only(request):
    """The model's block sizes and grids are measured on a Blackhole P100; host-only tests run anywhere."""
    if "device" in request.fixturenames and not is_blackhole():
        pytest.skip("Alpamayo 2 Edge runs on Blackhole only")

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack

import pytest


@pytest.fixture
def make_two_bank_case(mesh_device):
    """Release each case before the mesh closes, even on a failed check."""
    from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import TwoBankSparseSdpaPerfCase

    with ExitStack() as cleanup:

        def build(prior, **kwargs):
            case = TwoBankSparseSdpaPerfCase(mesh_device, prior, **kwargs)
            cleanup.callback(case.free)
            return case

        yield build

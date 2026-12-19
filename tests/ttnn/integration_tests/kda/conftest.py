# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

# Production KDA uses the sequence-parallel relay and QKV convolution with carry.
if os.getenv("CI") == "true" or "TT_GH_CI_INFRA" in os.environ:
    collect_ignore = [
        "test_affine_exclusive_scan.py",
        "test_affine_exclusive_scan_mesh.py",
        "test_chain_affine_transforms.py",
        "test_chain_affine_transforms_mesh.py",
        "test_chain_sp_recurrence_mesh.py",
        "test_qkv_causal_conv1d_silu_mesh.py",
        "test_recurrent_chunk_scan.py",
        "test_recurrent_chunk_scan_mesh.py",
        "test_sigmoid_gated_rms_norm.py",
    ]


@pytest.fixture
def isolated_program_cache(device):
    # Setup: give the test an enabled, empty program cache.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()

    # Yield control to pytest to execute the test.
    yield

    # Teardown: remove programs created by the test and restore the enabled, empty state.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()


@pytest.fixture
def zero_actual_start(device):
    from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start

    return make_actual_start(device, 0)

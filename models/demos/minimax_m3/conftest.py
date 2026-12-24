# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import sys

import pytest

from models.demos.minimax_m3.tt.model_config import ModelArgs


def pytest_addoption(parser):
    parser.addoption("--skip-model-load", action="store_true", default=False, help="Skip loading the model state dict")


@pytest.fixture(scope="session")
def state_dict(request):
    load_model = not request.config.getoption("--skip-model-load")
    model_path = os.getenv("HF_MODEL", None)
    if model_path is None or not load_model:
        return {}
    else:
        return ModelArgs.load_state_dict(model_path, dummy_weights=False)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Release cached MoEBlock resources before the test's fixtures close the mesh."""
    mbf = sys.modules.get("models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn")
    if mbf is not None:
        mbf.release_blocks()
    return (yield)

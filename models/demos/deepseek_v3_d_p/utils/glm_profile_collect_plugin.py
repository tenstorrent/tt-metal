# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Collect Galaxy parameter IDs on a Linux prep host; NEVER execute with this plugin.

The mock descriptor supplies Blackhole architecture. Only the sparse-MLA helper
that counts physical /dev nodes needs an explicit collection-only count override.
Galaxy execution must recollect without this plugin and require identical IDs.
"""
import os
from pathlib import Path
import pytest


def pytest_configure(config):
    if not config.option.collectonly:
        raise pytest.UsageError("GLM mock inventory plugin is collection-only; hardware execution is forbidden")
    descriptor = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not descriptor or not Path(descriptor).is_file():
        raise pytest.UsageError("GLM mock inventory requires an explicit existing mock cluster descriptor")
    import ttnn
    if not ttnn.device.is_blackhole():
        raise pytest.UsageError("GLM Galaxy inventory requires a Blackhole mock descriptor")
    from models.demos.deepseek_v3_d_p.tests.sparse_mla import sparse_mla_mesh
    sparse_mla_mesh.detect_num_devices = lambda: 32


def pytest_report_header(config):
    return "GLM inventory: MOCK BLACKHOLE GALAXY; no hardware validation; recollect on Galaxy before execution"

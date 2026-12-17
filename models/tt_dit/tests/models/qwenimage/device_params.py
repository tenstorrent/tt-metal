# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from models.tt_dit.utils.test import REQ_EXACT

QWEN_2X2 = QwenImagePipeline.get_device_params((2, 2), **REQ_EXACT)
QWEN_2X4 = QwenImagePipeline.get_device_params((2, 4), **REQ_EXACT)
QWEN_4X8 = QwenImagePipeline.get_device_params((4, 8), **REQ_EXACT)
# DBCache traces the leading block and the epilogue separately from the remaining blocks.
QWEN_DBCACHE_2X2 = QwenImagePipeline.get_device_params(
    (2, 2), trace_region_size=int(QWEN_2X2["trace_region_size"] * 1.1), **REQ_EXACT
)
QWEN_DBCACHE_2X4 = QwenImagePipeline.get_device_params(
    (2, 4), trace_region_size=int(QWEN_2X4["trace_region_size"] * 1.1), **REQ_EXACT
)
QWEN_DBCACHE_4X8 = QwenImagePipeline.get_device_params(
    (4, 8), trace_region_size=int(QWEN_4X8["trace_region_size"] * 1.1), **REQ_EXACT
)
QWEN_EDIT_2X2 = QwenImagePipeline.get_device_params((2, 2), edit=True, **REQ_EXACT)
QWEN_EDIT_2X4 = QwenImagePipeline.get_device_params((2, 4), edit=True, **REQ_EXACT)
QWEN_EDIT_4X8 = QwenImagePipeline.get_device_params((4, 8), edit=True, **REQ_EXACT)

# (mesh_device, device_params) rows. A row whose mesh the machine doesn't have skips itself.
MESH_DEVICE_PARAMS = [
    pytest.param((2, 2), QWEN_2X2, id="2x2"),
    pytest.param((2, 4), QWEN_2X4, id="2x4"),
    pytest.param((4, 8), QWEN_4X8, id="4x8"),
]
DBCACHE_MESH_DEVICE_PARAMS = [
    pytest.param((2, 2), QWEN_DBCACHE_2X2, id="2x2"),
    pytest.param((2, 4), QWEN_DBCACHE_2X4, id="2x4"),
    pytest.param((4, 8), QWEN_DBCACHE_4X8, id="4x8"),
]
EDIT_MESH_DEVICE_PARAMS = [
    pytest.param((2, 2), QWEN_EDIT_2X2, id="2x2"),
    pytest.param((2, 4), QWEN_EDIT_2X4, id="2x4"),
    pytest.param((4, 8), QWEN_EDIT_4X8, id="4x8"),
]

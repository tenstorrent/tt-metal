# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Golden trace and mesh helpers for Mistral Large 4 tests."""

import importlib.util
import os
import sys
from functools import cache
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

ADAPTER = MistralLarge4Adapter()
CHECKPOINT_DIR = Path(ADAPTER.hf_model_path)
# The adapter's golden trace (PREFILL_TRACE_DIR overrides); its reader, debug_trace_io.py, sits one level up.
TRACE_DIR = Path(os.environ.get("PREFILL_TRACE_DIR") or ADAPTER.test_prefill_trace_default)
TRACE_ROOT = TRACE_DIR.parent
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))

NUM_LINKS = 1  # the prefill runtime's default

needs_checkpoint = pytest.mark.skipif(
    not (CHECKPOINT_DIR / INDEX_FILE).is_file(),
    reason=f"no Mistral Large 4 checkpoint at {CHECKPOINT_DIR}",
)
needs_trace = pytest.mark.skipif(not (TRACE_DIR / "index.json").is_file(), reason=f"no golden trace at {TRACE_DIR}")


@cache
def trace_reader():
    """The trace's own reader (debug_trace_io.py next to the traces), loaded without touching sys.path."""
    spec = importlib.util.spec_from_file_location("ml4_debug_trace_io", TRACE_ROOT / "debug_trace_io.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module.ChunkedTraceReader(TRACE_DIR)


def rows_to_mesh(mesh_device, rows: torch.Tensor):
    """Host rows ``[chunk, hidden]`` as the block's input: rows over SP, hidden over TP, bf16 tiles in DRAM."""
    dims = [None, None]
    dims[SP_AXIS], dims[TP_AXIS] = -2, -1
    return ttnn.from_torch(
        rows.to(torch.bfloat16).reshape(1, 1, *rows.shape),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
    )

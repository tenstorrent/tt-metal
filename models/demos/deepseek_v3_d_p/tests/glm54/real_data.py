# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop layers on a real prompt, for the two-bank perf tests: the counterpart of GLM-5.3's ``RealData``
(tests/sparse_mla/perf_cases.py) and ``glm_1m_topk`` (kv_dispatch_test_data.py) on GLM-5.4's own weights and activations.

The capture is a Galaxy prefill of the 1M request GLM-5.3's cases use (LayerOutputCapture in
test_prefill_transformer_chunked.py), its streams numbered by position in the execution order: layer outputs of rows
[0, 517120), and the full loop layers' top-k of the last chunk.
"""

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import GLM_1M_START
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

REAL_DATA_TRACE = Path(
    os.environ.get(
        "GLM54_MLA_REAL_DATA_TRACE",
        "/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-Cache/golden_traces/glm54-real-prompt-1020k",
    )
)
# The full loop layers whose top-k picks the median and the most distinct earlier rows, at 512K and at 1M.
REAL_DATA_LAYERS = {"L34-median": 34, "L42-max": 42}
LOOP_1M_LAYERS = {"L38-median": 38, "L46-max": 46}
LOOP_LENGTH = GLM54Config.LOOP_LAST_LAYER - GLM54Config.LOOP_FIRST_LAYER + 1


@functools.cache
def _checkpoint() -> GLM54Checkpoint:
    return GLM54Checkpoint(GLM54Adapter().hf_model_path)


@dataclass(frozen=True)
class GLM54RealData:
    """A full loop layer on the real prompt: its pretrained weights and its input in both loop passes (the previous
    layer's captured output in that pass, normalized by the layer's input RMSNorm)."""

    layer: int
    trace_dir: Path = REAL_DATA_TRACE

    def captured(self, loop_pass: int) -> Path:
        # The first loop layer reads the previous pass's gate output, which the capture does not hold.
        assert GLM54Config.LOOP_FIRST_LAYER < self.layer <= GLM54Config.LOOP_LAST_LAYER, self.layer
        position = self.layer - 1 + (loop_pass - 1) * LOOP_LENGTH
        return self.trace_dir / "decoder_io" / f"decoder_output_layer_{position}"

    def missing(self) -> str | None:
        """Why this machine can't run it, or None."""
        for loop_pass in (1, 2):
            if not self.captured(loop_pass).exists():
                return f"real-data capture {self.captured(loop_pass)} not found"
        path = Path(GLM54Adapter().hf_model_path)
        if not (path / "model.safetensors.index.json").exists():
            return f"GLM-5.4 checkpoint {path} not found"
        return None

    def weights(self, config) -> dict:
        return _checkpoint().attention_weights(self.layer)

    def raw_input(self, start: int, end: int, loop_pass: int) -> torch.Tensor:
        """Rows [start, end) of the layer's input before its norm, [end - start, hidden]."""
        captured = self.captured(loop_pass)
        h = read_sharded_rows(captured, captured.name, start, end)
        assert h.shape[0] == end - start, f"{captured} holds rows up to {start + h.shape[0]}, need {end}"
        return h

    def layer_input(self, config, start: int, end: int, loop_pass: int = 1) -> torch.Tensor:
        """Rows [start, end) of the layer's attention input, [1, 1, end - start, hidden] bf16."""
        h = rms_norm(self.raw_input(start, end, loop_pass), self._input_norm, config.rms_norm_eps)
        return h.to(torch.bfloat16).reshape(1, 1, end - start, -1)

    @functools.cached_property
    def _input_norm(self) -> torch.Tensor:
        return _checkpoint().tensors({"w": f"model.language_model.layers.{self.layer}.input_layernorm.weight"})["w"]


def loop_1m_topk(layer: int, *, required: bool = False) -> np.ndarray:
    """Full loop layer ``layer``'s top-k of the 1M request's last chunk, in natural row order."""
    key = f"dsa_topk_indices_layer_{layer}"
    captured = REAL_DATA_TRACE / "dsa" / key
    if not captured.exists():
        reason = f"GLM-5.4 1M top-k not found: {captured}"
        pytest.fail(reason) if required else pytest.skip(reason)
    return read_sharded_rows(captured, key, GLM_1M_START, GLM_1M_START + PREFILL_CHUNK_TOKENS).numpy().astype(np.int64)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image connector (proj_in -> 28 bidirectional Qwen2 layers -> norm -> proj_out) on a 4x8 Blackhole Galaxy with
the real weights, both spec prompts, against transformers' Qwen2 on the CPU (the class the reference pipeline loads)
in bf16 and fp32.

- test_connector_layers: single layers (0, 13, 27) from the CPU reference's bf16 hidden state at that layer.
- test_connector: the whole path from the MLLM's query states (MING_REFERENCE/cpu), against the reference pipeline's
  saved outputs and the CPU fp32 run; the warm time.

The CPU layers run with the pipeline's all-ones additive mask and `is_causal = False`, as the reference's
`load_image_gen_modules` sets them, so the result does not depend on how a transformers version builds masks; the
test checks that the CPU run reproduces the saved pipeline tensors.
"""

from __future__ import annotations

import copy
import functools
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict
from models.tt_dit.tests.models.ming_image.common import (
    DEVICE_PARAMS,
    MESH_SHAPE,
    Checks,
    load,
    reference_dir,
    weights_dir,
)
from models.tt_dit.utils import tensor as tensor_utils

LAYERS = (0, 13, 27)
PROMPTS = (0, 1)
# Layer 0's update is dominated by attention logits of |x| ~ 7400, where the fp32 composite attention is ~1.8 % off;
# the bf16 reference is 4.8 % off fp32 there, so layer 0 is gated against fp32 with these bars.
LAYER0_BARS = dict(pcc=0.9998, rrmse=0.02)

MESH_PARAMS = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8"]
)


class _CpuConnector:
    def __init__(self, weights) -> None:
        from safetensors import safe_open
        from transformers import Qwen2ForCausalLM

        model = Qwen2ForCausalLM.from_pretrained(weights / "connector", dtype=torch.float32, attn_implementation="sdpa")
        self.m = {torch.float32: model.model.eval()}
        self.m[torch.bfloat16] = copy.deepcopy(model.model).to(torch.bfloat16).eval()
        for m in self.m.values():
            for layer in m.layers:
                layer.self_attn.is_causal = False
        self.proj = {}
        with safe_open(weights / "mlp" / "model.safetensors", "pt") as f:
            for name in ("proj_in", "proj_out"):
                w, b = f.get_tensor(f"{name}.weight"), f.get_tensor(f"{name}.bias")
                lin = torch.nn.Linear(w.shape[1], w.shape[0])
                lin.load_state_dict({"weight": w, "bias": b})
                self.proj[(name, torch.float32)] = lin.eval()
                self.proj[(name, torch.bfloat16)] = copy.deepcopy(lin).to(torch.bfloat16).eval()

    @torch.no_grad()
    def layers(
        self, x: torch.Tensor, dtype: torch.dtype, start: int = 0, stop: int | None = None
    ) -> list[torch.Tensor]:
        """[input of layer `start`, ..., output of layer `stop - 1`]; `stop` None: all layers, then the final norm."""
        m = self.m[dtype]
        x = x.to(dtype)
        pos = torch.arange(x.shape[1])[None]
        cos_sin = m.rotary_emb(x, pos)
        mask = torch.ones(1, 1, x.shape[1], x.shape[1], dtype=dtype)
        out = [x]
        for layer in m.layers[start : len(m.layers) if stop is None else stop]:
            x = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
            x = x[0] if isinstance(x, tuple) else x
            out.append(x)
        if stop is None:
            out.append(m.norm(x))
        return out

    @torch.no_grad()
    def full(self, query: torch.Tensor, dtype: torch.dtype) -> list[torch.Tensor]:
        """(proj_in output, connector output, proj_out output)."""
        proj_in_out = self.proj[("proj_in", dtype)](query.to(dtype))
        connector_out = self.layers(proj_in_out, dtype)[-1]
        return [proj_in_out, connector_out, self.proj[("proj_out", dtype)](connector_out)]


@functools.cache
def _cpu_connector() -> _CpuConnector:
    return _CpuConnector(weights_dir())


def _to_device(x: torch.Tensor, mesh_device) -> ttnn.Tensor:
    return tensor_utils.from_torch(x.to(torch.bfloat16), device=mesh_device)


@MESH_PARAMS
def test_connector_layers(mesh_device) -> None:
    ref = reference_dir("cpu")
    checks = Checks("connector_layers")
    cpu = _cpu_connector()

    # a connector holding only the tested layers
    full_state = load_connector_state_dict(weights_dir())
    state = {k: v for k, v in full_state.items() if not k.startswith("layers.")}
    for i, index in enumerate(LAYERS):
        prefix = f"layers.{index}."
        state.update({f"layers.{i}.{k[len(prefix):]}": v for k, v in full_state.items() if k.startswith(prefix)})
    model = MingConnector(
        MingConnectorConfig.from_checkpoint(weights_dir(), num_layers=len(LAYERS)), mesh_device=mesh_device
    )
    model.load_torch_state_dict(state)

    for p in PROMPTS:
        hs = cpu.layers(load(ref, f"p{p}_proj_in_out"), torch.bfloat16, 0, max(LAYERS) + 1)
        for i, index in enumerate(LAYERS):
            x = hs[index]
            ref16 = hs[index + 1].float()
            ref32 = cpu.layers(x.float(), torch.float32, index, index + 1)[-1]
            out = tensor_utils.to_torch(model.forward_layer(i, _to_device(x, mesh_device))).float()
            tag = f"p{p} layer {index}"
            if index == 0:
                checks(f"{tag} vs fp32", ref32, out, **LAYER0_BARS)
                checks(f"{tag} vs bf16", ref16, out, gate=False)
            else:
                checks(f"{tag} vs fp32", ref32, out)
                checks(f"{tag} vs bf16", ref16, out)
            # the layer's update alone, which a residual-dominated metric would hide
            checks(f"{tag} update vs fp32", ref32 - x.float(), out - x.float(), gate=False)
    checks.finish()


@MESH_PARAMS
def test_connector(mesh_device) -> None:
    ref = reference_dir("cpu")
    checks = Checks("connector")
    cpu = _cpu_connector()
    model = MingConnector(MingConnectorConfig.from_checkpoint(weights_dir()), mesh_device=mesh_device)
    model.load_torch_state_dict(load_connector_state_dict(weights_dir()))

    names = ("proj_in", "connector", "proj_out")
    for p in PROMPTS:
        query = load(ref, f"p{p}_mllm_query_final")  # [1, 256, 2048] bf16
        saved = [load(ref, f"p{p}_{n}_out").float() for n in names]
        ref16 = [t.float() for t in cpu.full(query, torch.bfloat16)]
        ref32 = cpu.full(query.float(), torch.float32)
        for n, s, r16 in zip(names, saved, ref16):
            checks(f"p{p} {n}: CPU bf16 rerun vs saved", s, r16)

        tt_query = _to_device(query, mesh_device)
        outs = [tensor_utils.to_torch(t).float() for t in model.forward(tt_query, output_intermediates=True)]
        for n, s, r32, o in zip(names, saved, ref32, outs):
            checks(f"p{p} {n} vs saved bf16", s, o)
            checks(f"p{p} {n} vs fp32", r32, o)

        if p == 0:
            times = []
            for _ in range(3):
                ttnn.synchronize_device(mesh_device)
                t = time.time()
                model.forward(tt_query)
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t)
            logger.info(f"connector: warm {min(times) * 1000:.1f} ms")
    checks.finish()

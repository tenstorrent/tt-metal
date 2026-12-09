# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image connector path on a 4x8 Blackhole Galaxy, real weights, both spec prompts.

1. test_connector_layers: single Qwen2 decoder layers (0, 13, 27) vs transformers' Qwen2DecoderLayer on the CPU,
   from the reference's bf16 hidden state at that layer; gated vs the CPU fp32 layer (and vs bf16 for 13, 27).
2. test_connector_full: query-token selection from the MLLM's final states (on device) -> proj_in -> 28 layers ->
   final norm -> proj_out, vs the pipeline's saved tensors (RUN/reference/cpu: p*_proj_in_out, p*_connector_out,
   p*_proj_out_out = p*_cond_learnable), plus the reference's own bf16-vs-fp32 difference (the precision floor),
   precision variants and the warm device time.

The CPU reference is transformers' Qwen2 (the class the pipeline loads for connector/) in bf16 like the pipeline,
and in fp32 for the floor. Its layers are driven one by one with the pipeline's all-ones 4D additive mask and
`is_causal = False` (as `load_image_gen_modules` sets), so the result does not depend on how a transformers
version builds masks; the test checks that it reproduces the saved pipeline tensors.

Env: MING_WEIGHTS (checkpoint), MING_REF (reference tensors; default <run root>/reference/cpu).
"""

from __future__ import annotations

import copy
import functools
import json
import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

from models.tt_dit.encoders.ming_image.connector import (
    MingConnector,
    MingConnectorConfig,
    load_connector_state_dict,
    query_states_to_device,
    query_token_start,
    select_query_states,
)
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import line_params_req_exact_devices

PCC_BAR = 0.9999
RRMSE_BAR = 0.01
LAYER_INDICES = (0, 13, 27)
PROMPTS = (0, 1)
SEQ = 256
DEVICE_PARAMS = [{**line_params_req_exact_devices}]
# (residual_fp32, linear_fidelity); the first entry is MingConnectorConfig's default and is the gated one
VARIANTS = [(True, "hifi4"), (False, "hifi2"), (False, "hifi4"), (True, "hifi2")]
# Layer 0 bar, lowered with a measured reason (job 266712): its update is dominated by the attention, whose
# dense fp32 composite is 1.8% off at the connector's |logit| ~ 7400 (stage 1b, lowered op bar 0.9998 / 2%);
# device vs CPU fp32 is 1.28% / 0.99992 (prompt 0), while the reference's own bf16 run is 4.8% / 0.99885 off fp32
# at this layer, so the gate is against the fp32 reference and the bf16 comparison is info.
LAYER0_BARS = dict(pcc=0.9998, rrmse=0.02)


def _weights() -> Path:
    root = os.environ.get("MING_WEIGHTS")
    if not root or not (Path(root) / "connector" / "config.json").exists():
        pytest.skip("MING_WEIGHTS not available")
    return Path(root)


def _ref_dir() -> Path:
    ref = os.environ.get("MING_REF")
    if ref is None:
        ref = str(_weights().parent.parent / "reference" / "cpu")
    if not (Path(ref) / "manifest.json").exists():
        pytest.skip(f"reference tensors not found in {ref}")
    return Path(ref)


def _load_ref(name: str) -> torch.Tensor:
    return torch.load(_ref_dir() / f"{name}.pt", map_location="cpu")


# ----------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    a = ref.detach().flatten().to(torch.float64)
    b = out.detach().flatten().to(torch.float64)
    if not torch.isfinite(b).all():
        return float("nan"), float("nan")
    a0, b0 = a - a.mean(), b - b.mean()
    pcc = (a0 @ b0 / (a0.norm() * b0.norm())).item()
    rrmse = ((a - b).pow(2).mean().sqrt() / a.std()).item()
    return pcc, rrmse


class _Results:
    def __init__(self, test: str) -> None:
        self.test = test
        self.failed: list[str] = []

    def check(self, case: str, ref, out, *, pcc: float = PCC_BAR, rrmse: float = RRMSE_BAR) -> None:
        p, r = _metrics(ref, out)
        ok = p >= pcc and r <= rrmse
        logger.info(
            f"RESULT|{self.test}|{case}|shape={list(ref.shape)}|pcc={p:.6f}|rrmse={r * 100:.3f}%|"
            f"bars=pcc>={pcc},rrmse<={rrmse * 100:.1f}%|{'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            self.failed.append(f"{case}: pcc={p:.6f} rrmse={r * 100:.3f}%")

    def info(self, case: str, ref, out) -> tuple[float, float]:
        p, r = _metrics(ref, out)
        logger.info(f"RESULT|{self.test}|{case}|shape={list(ref.shape)}|pcc={p:.6f}|rrmse={r * 100:.3f}%|INFO")
        return p, r

    def finish(self) -> None:
        assert not self.failed, "; ".join(self.failed)


# ----------------------------------------------------------------------------------------------------------
# CPU reference: transformers Qwen2 + the pipeline's proj_in / proj_out
# ----------------------------------------------------------------------------------------------------------


class _CpuConnector:
    def __init__(self, weights: Path) -> None:
        from safetensors import safe_open
        from transformers import Qwen2ForCausalLM

        t0 = time.time()
        model = Qwen2ForCausalLM.from_pretrained(weights / "connector", dtype=torch.float32, attn_implementation="sdpa")
        self.m = {torch.float32: model.model.eval()}
        self.m[torch.bfloat16] = copy.deepcopy(model.model).to(torch.bfloat16).eval()
        for m in self.m.values():
            for layer in m.layers:
                layer.self_attn.is_causal = False  # as load_image_gen_modules does
        self.proj = {}
        with safe_open(weights / "mlp" / "model.safetensors", "pt") as f:
            for name in ("proj_in", "proj_out"):
                w, b = f.get_tensor(f"{name}.weight"), f.get_tensor(f"{name}.bias")
                lin = torch.nn.Linear(w.shape[1], w.shape[0])
                lin.load_state_dict({"weight": w, "bias": b})
                self.proj[(name, torch.float32)] = lin.eval()
                self.proj[(name, torch.bfloat16)] = copy.deepcopy(lin).to(torch.bfloat16).eval()
        import transformers

        logger.info(f"CPU reference: transformers {transformers.__version__}, loaded in {time.time() - t0:.1f}s")

    @torch.no_grad()
    def layers(self, x: torch.Tensor, dtype: torch.dtype, start: int = 0, stop: int | None = None) -> list[torch.Tensor]:
        """Hidden states [input of layer start, ..., output of layer stop - 1] (stop None: all 28 + final norm)."""
        m = self.m[dtype]
        x = x.to(dtype)
        pos = torch.arange(x.shape[1])[None]
        cos_sin = m.rotary_emb(x, pos)
        mask = torch.ones(1, 1, x.shape[1], x.shape[1], dtype=dtype)  # the pipeline's mask: all ones, additive
        out = [x]
        for layer in m.layers[start : len(m.layers) if stop is None else stop]:
            x = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
            x = x[0] if isinstance(x, tuple) else x
            out.append(x)
        if stop is None:
            out.append(m.norm(x))
        return out

    @torch.no_grad()
    def full(self, query: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj_in_out = self.proj[("proj_in", dtype)](query.to(dtype))
        connector_out = self.layers(proj_in_out, dtype)[-1]
        return proj_in_out, connector_out, self.proj[("proj_out", dtype)](connector_out)


@functools.lru_cache(maxsize=1)
def _cpu_connector(weights: str) -> _CpuConnector:
    return _CpuConnector(Path(weights))


@functools.lru_cache(maxsize=1)
def _state_dict(weights: str) -> dict[str, torch.Tensor]:
    return load_connector_state_dict(weights)


def _to_torch(t: ttnn.Tensor) -> torch.Tensor:
    return tensor.to_torch(t).float()


# ----------------------------------------------------------------------------------------------------------
# 1. single decoder layers
# ----------------------------------------------------------------------------------------------------------


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_connector_layers(mesh_device) -> None:
    weights = _weights()
    res = _Results("connector_layers")
    cpu = _cpu_connector(str(weights))

    # a model holding only the tested layers
    full_state = _state_dict(str(weights))
    state = {k: v for k, v in full_state.items() if not k.startswith("layers.")}
    for i, layer_index in enumerate(LAYER_INDICES):
        prefix = f"layers.{layer_index}."
        state.update({f"layers.{i}.{k[len(prefix):]}": v for k, v in full_state.items() if k.startswith(prefix)})
    config = MingConnectorConfig.from_checkpoint(weights, num_layers=len(LAYER_INDICES))
    t0 = time.time()
    model = MingConnector(config, mesh_device=mesh_device)
    model.load_torch_state_dict(state)
    logger.info(f"device model ({len(LAYER_INDICES)} layers) loaded in {time.time() - t0:.1f}s")

    for p in PROMPTS:
        x0 = _load_ref(f"p{p}_proj_in_out")  # [1, 256, 1536] bf16, the connector input
        hs = cpu.layers(x0, torch.bfloat16, 0, max(LAYER_INDICES) + 1)
        for i, layer_index in enumerate(LAYER_INDICES):
            x = hs[layer_index]
            ref16 = hs[layer_index + 1].float()
            ref32 = cpu.layers(x.float(), torch.float32, layer_index, layer_index + 1)[-1]
            res.info(f"p{p}_layer{layer_index}_FLOOR_cpu_bf16_vs_fp32", ref32, ref16)
            for residual_fp32, fidelity in VARIANTS:
                model.set_precision(residual_fp32=residual_fp32, linear_fidelity=fidelity)
                out = _to_torch(model.forward_layer(i, query_states_to_device(x, device=mesh_device)))
                tag = f"p{p}_layer{layer_index}_{'fp32res' if residual_fp32 else 'bf16res'}_{fidelity}"
                if (residual_fp32, fidelity) == VARIANTS[0]:
                    if layer_index == 0:
                        res.check(f"{tag}_vs_cpu_fp32", ref32, out, **LAYER0_BARS)
                        res.info(f"{tag}_vs_cpu_bf16", ref16, out)
                    else:
                        res.check(f"{tag}_vs_cpu_fp32", ref32, out)
                        res.check(f"{tag}_vs_cpu_bf16", ref16, out)
                else:
                    res.info(f"{tag}_vs_cpu_bf16", ref16, out)
                    res.info(f"{tag}_vs_cpu_fp32", ref32, out)
            # the update the layer adds (output - input), where a residual-dominated metric would hide errors
            model.set_precision(residual_fp32=VARIANTS[0][0], linear_fidelity=VARIANTS[0][1])
            out = _to_torch(model.forward_layer(i, query_states_to_device(x, device=mesh_device)))
            res.info(f"p{p}_layer{layer_index}_update_vs_cpu_fp32", ref32 - x.float(), out - x.float())

    res.finish()


# ----------------------------------------------------------------------------------------------------------
# 2. full connector path
# ----------------------------------------------------------------------------------------------------------


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_connector_full(mesh_device) -> None:
    weights = _weights()
    res = _Results("connector_full")
    cpu = _cpu_connector(str(weights))
    image_patch_token = json.loads((weights / "config.json").read_text())["llm_config"]["image_patch_token"]

    config = MingConnectorConfig.from_checkpoint(weights)
    assert (config.residual_fp32, config.linear_fidelity) == VARIANTS[0]
    t0 = time.time()
    state = _state_dict(str(weights))
    logger.info(f"state dict read in {time.time() - t0:.1f}s")
    t0 = time.time()
    model = MingConnector(config, mesh_device=mesh_device)
    model.load_torch_state_dict(state)
    logger.info(f"device model loaded (replicated on {mesh_device.get_num_devices()} devices) in {time.time() - t0:.1f}s")

    names = ("proj_in_out", "connector_out", "proj_out_out")
    for p in PROMPTS:
        query = _load_ref(f"p{p}_mllm_query_final")  # [1, 256, 2048] bf16
        saved = [_load_ref(f"p{p}_{n}").float() for n in names]
        torch.testing.assert_close(_load_ref(f"p{p}_cond_learnable").float(), saved[2], rtol=0, atol=0)

        # CPU: the bf16 reference must reproduce the pipeline's tensors; fp32 gives the floor
        t0 = time.time()
        ref16 = [t.float() for t in cpu.full(query, torch.bfloat16)]
        ref32 = cpu.full(query.float(), torch.float32)
        logger.info(f"CPU reference p{p} (bf16 + fp32) {time.time() - t0:.1f}s")
        for n, s, r16, r32 in zip(names, saved, ref16, ref32):
            res.check(f"p{p}_{n}_SANITY_cpu_bf16_rerun_vs_saved", s, r16)
            res.info(f"p{p}_{n}_FLOOR_saved_bf16_vs_cpu_fp32", r32, s)

        # query-token selection on device from the MLLM's final states (hidden_states[20] = final norm output)
        hs_final = _load_ref(f"p{p}_mllm_hidden_states_all")[-1:]  # [1, S, 2048]
        start = query_token_start(_load_ref(f"p{p}_mllm_input_ids"), image_patch_token)
        tt_query = select_query_states(query_states_to_device(hs_final, device=mesh_device), start)
        sel = _to_torch(tt_query)
        res_ok = torch.equal(sel, query.float())
        logger.info(f"RESULT|{res.test}|p{p}_query_selection_start{start}|exact={res_ok}|{'PASS' if res_ok else 'FAIL'}")
        if not res_ok:
            res.failed.append(f"p{p} query selection differs from p{p}_mllm_query_final")

        for residual_fp32, fidelity in VARIANTS:
            model.set_precision(residual_fp32=residual_fp32, linear_fidelity=fidelity)
            tag = f"{'fp32res' if residual_fp32 else 'bf16res'}_{fidelity}"
            outs = model.forward(tt_query, output_intermediates=True)  # compile run
            times = []
            for _ in range(3):
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                warm = model.forward(tt_query)
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t0)
                ttnn.deallocate(warm)
            logger.info(f"RESULT|{res.test}|p{p}_{tag}_warm_device_time|ms={[round(t * 1000, 2) for t in times]}|INFO")
            outs = [_to_torch(t) for t in outs]
            for n, s, r32, o in zip(names, saved, ref32, outs):
                case = f"p{p}_{n}_{tag}"
                if (residual_fp32, fidelity) == VARIANTS[0]:
                    res.check(f"{case}_vs_saved_bf16", s, o)
                    res.check(f"{case}_vs_cpu_fp32", r32, o)
                else:
                    res.info(f"{case}_vs_saved_bf16", s, o)
                    res.info(f"{case}_vs_cpu_fp32", r32, o)
        model.set_precision(residual_fp32=VARIANTS[0][0], linear_fidelity=VARIANTS[0][1])
        out = _to_torch(model.forward(tt_query))
        assert_quality(saved[2], out)  # one-line PCC / CCC / RMSE summary in the tt_dit format

    res.finish()

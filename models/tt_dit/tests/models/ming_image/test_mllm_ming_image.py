# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image MLLM (BailingMoeV2 prefill) and proj_directvlm on a 4x8 Blackhole Galaxy with the real weights, against
the CPU reference (MING_REFERENCE/cpu), for both spec prompts.

- test_mllm_layer: one decoder layer from the reference's input of that layer (layer 0 dense, layers 1 and 11 MoE),
  with the share of tokens routed to a different expert set.
- test_mllm_prefill: the 20-layer prefill from the token ids, gated at hidden_states[5] and [12] (text rows) and
  proj_directvlm from the reference's input; the warm prefill time.

The full-depth outputs (hidden_states[20], the query states and proj_directvlm of the prefill) are reported, not
gated: the bf16 reference is itself 2.7-20 % (RMSE/std) away from the same model in fp32 there, mostly from MoE router
near-ties that flip expert sets, so a stage bar against it measures the reference's rounding. The pipeline test
covers them end to end.
"""

from __future__ import annotations

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.encoders.ming_image.mllm import MingMllm
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.ming_image.common import (
    DEVICE_PARAMS,
    MESH_SHAPE,
    Checks,
    load,
    reference_dir,
    weights_dir,
)
from models.tt_dit.utils import tensor as tensor_utils

PROMPTS = (0, 1)
# Largest share of tokens whose expert set may differ from the reference's in one layer fed the reference's input.
# The reference's own bf16 and fp32 runs differ on 13-15 of ~325 tokens at layer 1.
ROUTING_MISMATCH_MAX = 0.05

MESH_PARAMS = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8"]
)


def _mllm(mesh_device, **kwargs) -> MingMllm:
    ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    return MingMllm.from_checkpoint(weights_dir(), mesh_device=mesh_device, ccl_manager=ccl, **kwargs)


def _host(x: ttnn.Tensor, rows: int | None = None) -> torch.Tensor:
    t = tensor_utils.to_torch(x)
    t = t.reshape(-1, t.shape[-1])
    return (t if rows is None else t[:rows]).float()


def _check_inputs(model: MingMllm, ref, prompt: int):
    inputs = model.prepare_inputs(load(ref, f"p{prompt}_text_input_ids")[0])
    assert torch.equal(inputs.input_ids, load(ref, f"p{prompt}_mllm_input_ids")[0]), "prefill ids differ"
    assert torch.equal(inputs.image_mask, load(ref, f"p{prompt}_mllm_image_mask")[0, :, 0]), "image mask differs"
    assert torch.equal(inputs.position_ids, load(ref, f"p{prompt}_mllm_position_ids")[:, 0]), "positions differ"
    return inputs


@MESH_PARAMS
@pytest.mark.parametrize("layer", [0, 1, 11])
def test_mllm_layer(mesh_device, layer: int) -> None:
    ref = reference_dir("cpu")
    checks = Checks(f"mllm_layer{layer}")
    model = _mllm(mesh_device, layers=[layer], with_embeddings=False, with_final_norm=False, with_directvlm=False)

    for prompt in PROMPTS:
        inputs = _check_inputs(model, ref, prompt)
        seq_len = inputs.input_ids.shape[0]
        hs = load(ref, f"p{prompt}_mllm_hidden_states_all")
        out, _, routing = model.forward_layers(model.hidden_to_device(hs[layer]), inputs, layers=[layer])
        checks(f"p{prompt} S={seq_len}", hs[layer + 1].float(), _host(out, seq_len))
        if layer in routing:
            idx = tensor_utils.to_torch(routing[layer])
            idx = idx.reshape(-1, idx.shape[-1])[:seq_len].long()
            ref_idx = load(ref, f"p{prompt}_moe_topk_idx")[layer - 1].long()
            differ = int((idx.sort(-1).values != ref_idx.sort(-1).values).any(-1).sum())
            checks.expect(
                f"p{prompt} routing",
                differ <= ROUTING_MISMATCH_MAX * seq_len,
                f"{differ}/{seq_len} tokens with another expert set",
            )
    checks.finish()


@MESH_PARAMS
def test_mllm_prefill(mesh_device) -> None:
    ref = reference_dir("cpu")
    checks = Checks("mllm_prefill")
    model = _mllm(mesh_device)

    for prompt in PROMPTS:
        inputs = _check_inputs(model, ref, prompt)
        assert torch.equal(inputs.inputs_embeds, load(ref, f"p{prompt}_mllm_inputs_embeds")[0]), "embeddings differ"
        text_len = inputs.text_len
        tag = f"p{prompt}"

        dv = model.directvlm.forward(model.hidden_to_device(load(ref, f"p{prompt}_directvlm_in")[0]))
        checks(
            f"{tag} proj_directvlm from reference input",
            load(ref, f"p{prompt}_directvlm_out")[0].float(),
            _host(dv, text_len),
        )

        out = model.encode(inputs.input_ids[:text_len], keep_hidden_states={5, 12})
        for i in (5, 12):
            expected = load(ref, f"p{prompt}_mllm_hs{i:02d}_text")[0].float()
            checks(f"{tag} hidden_states[{i}] text rows", expected, _host(out.hidden_states[i], text_len))
        expected = load(ref, f"p{prompt}_mllm_hs20_text")[0].float()
        checks(f"{tag} hidden_states[20] text rows", expected, _host(out.hidden_states[20], text_len), gate=False)
        checks(
            f"{tag} query states",
            load(ref, f"p{prompt}_mllm_query_final")[0].float(),
            _host(out.query_states),
            gate=False,
        )
        expected = load(ref, f"p{prompt}_directvlm_out")[0].float()
        checks(f"{tag} proj_directvlm", expected, _host(out.directvlm_padded, text_len), gate=False)

        if prompt == 0:
            times = []
            for _ in range(3):
                ttnn.synchronize_device(mesh_device)
                t = time.time()
                model.encode(inputs.input_ids[:text_len])
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t)
            logger.info(
                f"MLLM prefill + proj_directvlm, S={inputs.input_ids.shape[0]}: warm {min(times) * 1000:.1f} ms"
            )
    checks.finish()

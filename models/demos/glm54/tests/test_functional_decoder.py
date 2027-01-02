# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 layer of each type on one chip against the CPU reference, with the published weights.

    GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_functional_decoder.py

The input is real text after the reference layers 0-2 (layer 0: the embeddings). Each step gets the reference's input, so an
error cannot hide in the next step: a prefill longer than the window of cycle 1, then decode steps.
"""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.glm54.reference.checkpoint_layout import PREFIX
from models.demos.glm54.reference.layer import ReferenceLayer
from models.demos.glm54.reference.weights import Checkpoint
from models.demos.glm54.tt.functional_decoder import DampGate, FunctionalLayer, StepInputs

MODEL = os.environ.get("GLM54_HF_MODEL")
PREFILL, DECODE, MAX_SEQ = 160, 4, 192
# A cycle 1 without its 128-token window gives 0.9996 (output) and 0.998 (added, decode) on layer 26, other mistakes less.
PCC, PCC_ADDED = 0.9999, 0.9995
TEXT = (
    "The Blackhole Galaxy has 32 chips. Each chip holds its own DRAM, and an Ethernet fabric connects the chips. "
    "A mixture-of-experts layer sends every token to a small number of experts. In 1969, the first message on ARPANET was "
    "'LO', because the system stopped after two letters. def add(a, b): return a + b. La maison est bleue. "
)

pytestmark = pytest.mark.skipif(MODEL is None, reason="GLM54_HF_MODEL is not set")


@pytest.fixture(scope="module")
def checkpoint():
    return Checkpoint(MODEL)


@pytest.fixture(scope="module")
def layer_inputs(checkpoint):
    """{first layer that reads it: hidden states [1, S, hidden]}: the embeddings and the output of the dense layers."""
    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(str(Path(MODEL) / "tokenizer.json")).encode(TEXT * 4).ids[: PREFILL + DECODE]
    assert len(ids) == PREFILL + DECODE
    name = PREFIX + "embed_tokens.weight"
    x = checkpoint.read([name])[name][torch.tensor(ids)][None]
    states = {0: x}
    for layer in range(checkpoint.cfg.first_k_dense_replace):
        x = ReferenceLayer(checkpoint.cfg, layer, checkpoint.layer(layer), MAX_SEQ).forward(x, 0)
    states[checkpoint.cfg.first_k_dense_replace] = x
    return states


def to_device(x: torch.Tensor, device) -> ttnn.Tensor:
    return ttnn.from_torch(x[None].float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def check(name: str, expected: torch.Tensor, got: ttnn.Tensor, threshold: float = PCC) -> None:
    got = ttnn.to_torch(got).float().reshape(expected.shape)
    ok, pcc = comp_pcc(expected.float(), got, threshold)
    logger.info(f"GLM54_LAYER {name}: PCC {pcc}")
    assert ok, f"{name}: PCC {pcc} < {threshold}"


@pytest.mark.parametrize("layer", [0, 3, 26], ids=["dense", "sparse", "loop"])
def test_layer(device, checkpoint, layer_inputs, layer):
    cfg = checkpoint.cfg
    missing = checkpoint.missing_files(checkpoint.layer_names(layer))
    if missing:
        pytest.skip(f"layer {layer} needs {sorted(missing)}")
    weights = checkpoint.layer(layer)
    reference = ReferenceLayer(cfg, layer, weights, MAX_SEQ)
    model = FunctionalLayer(device, cfg, layer, weights, max_seq=MAX_SEQ)
    x = layer_inputs[0 if layer == 0 else cfg.first_k_dense_replace]
    steps = [(0, PREFILL)] + [(PREFILL + i, 1) for i in range(DECODE)]
    for start, length in steps:
        step = StepInputs.build(device, cfg, start, length, MAX_SEQ)
        x_in = x[:, start : start + length]
        for cycle in range(cfg.loop_cycles if model.in_loop else 1):
            expected = reference.forward(x_in, start, cycle)
            got = model.forward(to_device(x_in, device), step, cycle)
            # the input is most of the output: compare what the layer adds as well
            check(f"{layer} cycle {cycle} positions {start}+{length}", expected, got)
            added = ttnn.subtract(got, to_device(x_in, device), dtype=ttnn.float32)
            check(
                f"{layer} cycle {cycle} positions {start}+{length} added",
                expected.float() - x_in.float(),
                added,
                PCC_ADDED,
            )
            x_in = expected


def test_damp_gate(device, checkpoint, layer_inputs):
    x_in = layer_inputs[checkpoint.cfg.first_k_dense_replace]
    x_out = x_in + 0.5 * x_in.roll(1, dims=1)
    for cycle in range(checkpoint.cfg.loop_cycles):
        weight, bias = checkpoint.gate(cycle)
        normed = torch.nn.functional.rms_norm(x_in.float(), (x_in.shape[-1],))
        beta = torch.sigmoid(torch.nn.functional.linear(normed, weight.float(), bias.float()))
        gate = DampGate(device, weight, bias)
        a, b = to_device(x_in, device), to_device(x_out, device)
        got = ttnn.to_torch(gate.beta(a)).float().reshape(beta.shape)
        logger.info(
            f"GLM54_GATE {cycle}: beta {beta.min():.4f}..{beta.max():.4f}, worst error {(got - beta).abs().max():.5f}"
        )
        torch.testing.assert_close(got, beta, atol=2e-3, rtol=0)
        check(f"gate {cycle}", x_in.float() + beta * (x_out.float() - x_in.float()), gate.forward(a, b))

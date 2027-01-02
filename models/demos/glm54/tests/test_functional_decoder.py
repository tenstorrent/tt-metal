# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 layer of each type against the CPU reference, with the published weights, on one chip and on the 8x4 mesh.

    GLM54_HF_MODEL=<GLM-5.4-BF16 folder> pytest models/demos/glm54/tests/test_functional_decoder.py [-k 1x1 | -k 8x4]

The input is book text after the reference layers 0-2 (layer 0: the embeddings). Each step gets the reference's input, so an
error cannot hide in the next step. The short test has one prefill longer than the window of cycle 1, then decode steps. The
long one has a chunked prefill above ``index_topk`` tokens: layer 26 computes a top-k and layer 27 shares it.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.glm53_flash.tt.mesh import mesh_device_params
from models.demos.glm54.reference.checkpoint_layout import PREFIX
from models.demos.glm54.reference.layer import ReferenceLayer
from models.demos.glm54.reference.stack import book_ids
from models.demos.glm54.reference.weights import Checkpoint
from models.demos.glm54.tt.cache_layout import CacheLayout
from models.demos.glm54.tt.config import GLM54Config
from models.demos.glm54.tt.functional_decoder import (
    DampGate,
    FunctionalIndexer,
    FunctionalLayer,
    Ops,
    StepInputs,
    split,
)

MODEL = os.environ.get("GLM54_HF_MODEL")
DECODE = 4
SHORT = [(0, 160)]
LONG = [(start, 1024) for start in range(0, 3072, 1024)]
# A cycle 1 without its 128-token window gives 0.9996 (output) and 0.998 (added, decode) on layer 26, other mistakes less.
PCC, PCC_ADDED = 0.9999, 0.9995
# If the 8th and the 9th expert of a decode token are this close, the chip can choose the other one. The output must then agree
# with the reference that has these two swapped.
NEAR_TIE = 2e-3
# the top-k on the chip ranks bf16 scores, the reference fp32 ones: picks near the limit can differ
TOPK_OVERLAP = 0.98

pytestmark = [
    pytest.mark.skipif(MODEL is None, reason="GLM54_HF_MODEL is not set"),
    pytest.mark.parametrize(
        "mesh_device, device_params",
        [pytest.param(shape, mesh_device_params(*shape), id="x".join(map(str, shape))) for shape in ((1, 1), (8, 4))],
        indirect=True,
    ),
]


@pytest.fixture(scope="module")
def checkpoint():
    return Checkpoint(MODEL)


def with_decode(chunks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The prefill chunks (start, length) and ``DECODE`` steps of one token."""
    end = sum(chunks[-1])
    return chunks + [(end + i, 1) for i in range(DECODE)]


def cache_length(steps: list[tuple[int, int]]) -> int:
    return ttnn.core.roundup(sum(steps[-1]), 1024)


@pytest.fixture(scope="module")
def hidden_states(checkpoint):
    """steps -> (embeddings, output of the dense layers), each [1, S, hidden]"""
    cfg, done = checkpoint.cfg, {}
    name = PREFIX + "embed_tokens.weight"

    def compute(steps):
        length = sum(steps[-1])
        if length not in done:
            ids = book_ids(MODEL, length)
            x = embeddings = checkpoint.read([name])[name][ids][None]
            for layer in range(cfg.first_k_dense_replace):
                reference = ReferenceLayer(cfg, layer, checkpoint.layer(layer), cache_length(steps))
                x = torch.cat([reference.forward(x[:, a : a + n], a) for a, n in steps], dim=1)
            done[length] = embeddings, x
        return done[length]

    return compute


def to_device(x: torch.Tensor, device) -> ttnn.Tensor:
    return ttnn.from_torch(
        x[None].float(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(device),
    )


def to_host(t: ttnn.Tensor) -> torch.Tensor:
    """The tensor of the first chip. Every chip must hold the same one."""
    first, *others = [ttnn.to_torch(chip).float() for chip in ttnn.get_device_tensors(t)]
    assert all(torch.equal(first, other) for other in others), "the chips hold different values"
    return first


def check(name: str, expected: torch.Tensor, got: ttnn.Tensor, threshold: float = PCC) -> None:
    ok, pcc = comp_pcc(expected.float(), to_host(got).reshape(expected.shape), threshold)
    logger.info(f"GLM54_LAYER {name}: PCC {pcc}")
    assert ok, f"{name}: PCC {pcc} < {threshold}"


def load(checkpoint, layer: int) -> dict[str, torch.Tensor]:
    missing = checkpoint.missing_files(checkpoint.layer_names(layer))
    if missing:
        pytest.skip(f"layer {layer} needs {sorted(missing)}")
    return checkpoint.layer(layer)


def check_topk(name: str, reference: ReferenceLayer, model: FunctionalLayer, start: int) -> None:
    """The share of the reference's picks that the chip also picks, over the rows that must choose."""
    picks = reference.topk[0]  # [S, k], k = index_topk once a chunk ends above it
    rows = [i for i in range(picks.shape[0]) if start + i >= model.cfg.index_topk]
    if not rows:
        return
    parts = [ttnn.to_torch(chip)[0, 0] for chip in ttnn.get_device_tensors(model.topk_mask)]
    kept = torch.empty(picks.shape[0], model.layout.max_seq, dtype=torch.bool)
    kept[:, model.layout.order()] = torch.cat(parts, dim=-1) == 0
    shared = [kept[i][picks[i]].float().mean().item() for i in rows]
    assert all(int(kept[i].sum()) == model.cfg.index_topk for i in rows)
    logger.info(f"GLM54_TOPK {name}: overlap mean {sum(shared) / len(shared):.5f} min {min(shared):.5f}")
    assert sum(shared) / len(shared) >= TOPK_OVERLAP


def run_layer(device, checkpoint, layer: int, x: torch.Tensor, steps, shared=None):
    """Every step and cycle of ``layer`` on both sides. ``shared``: the top-k of each step from the layer that computes it,
    (reference, chip). Returns the same for this layer, and the reference's cycle-0 output."""
    cfg, max_seq = checkpoint.cfg, cache_length(steps)
    chips = device.shape[0] * device.shape[1]
    layout = CacheLayout(chips, max_seq, block=1024 // chips)
    weights = load(checkpoint, layer)
    reference = ReferenceLayer(cfg, layer, weights, max_seq)
    model = FunctionalLayer(device, cfg, layer, weights, layout=layout)
    topk, outputs = [], []
    for n, (start, length) in enumerate(steps):
        step = StepInputs.build(device, cfg, start, length, layout)
        picks, mask = shared[n] if shared else (None, None)
        x_in = x[:, start : start + length]
        for cycle in range(cfg.loop_cycles if model.in_loop else 1):
            expected = reference.forward(x_in, start, cycle, picks)
            got = model.forward(to_device(x_in, device), step, cycle, mask)
            name = f"{layer} cycle {cycle} positions {start}+{length}"
            near_tie = length == 1 and model.sparse and reference.expert_margin < NEAR_TIE
            if near_tie and not comp_pcc(expected.float(), to_host(got).reshape(expected.shape), PCC)[0]:
                logger.info(
                    f"GLM54_TIE {name}: margin {reference.expert_margin:.1e}, compared with the swapped experts"
                )
                name, target = name + " swapped", reference.swapped
            else:
                target = expected
            # the input is most of the output: compare what the layer adds as well
            check(name, target, got)
            added = ttnn.subtract(got, to_device(x_in, device), dtype=ttnn.float32)
            check(name + " added", target.float() - x_in.float(), added, PCC_ADDED)
            if cycle == 0:
                outputs.append(expected)
                check_topk(name, reference, model, start)
            x_in = expected
        topk.append((reference.topk, model.topk_mask))
    return topk, torch.cat(outputs, dim=1)


@pytest.mark.parametrize("layer", [0, 3, 26], ids=["dense", "sparse", "loop"])
def test_layer(mesh_device, checkpoint, hidden_states, layer):
    steps = with_decode(SHORT)
    run_layer(mesh_device, checkpoint, layer, hidden_states(steps)[layer > 0], steps)


def test_layers_above_index_topk(mesh_device, checkpoint, hidden_states):
    steps = with_decode(LONG)
    assert sum(LONG[-1]) > checkpoint.cfg.index_topk
    topk, x = run_layer(mesh_device, checkpoint, 26, hidden_states(steps)[1], steps)
    run_layer(mesh_device, checkpoint, 27, x, steps, shared=topk)


@pytest.mark.parametrize("max_seq", [32 * 1024, 128 * 1024], ids=["32k", "128k"])
def test_best_of_all_chips(mesh_device, max_seq):
    """The selection over the chips: all scores are sent (few rows per chip) or only the best of each chip (many)."""
    indexer = FunctionalIndexer.__new__(FunctionalIndexer)  # the selection needs no weights
    Ops.__init__(indexer, mesh_device, GLM54Config(), ttnn.bfloat16, None)
    indexer.constants = {}
    torch.manual_seed(0)
    scores = torch.randn(1, 1, 3, max_seq).to(torch.bfloat16)
    kept = indexer._keep_best(split(scores, mesh_device, 3, layout=ttnn.ROW_MAJOR_LAYOUT))
    kept = torch.cat([ttnn.to_torch(chip) for chip in ttnn.get_device_tensors(kept)], dim=-1) == 0
    assert kept.shape[-1] == max_seq
    assert (kept.sum(-1) == indexer.cfg.index_topk).all()
    for row in range(scores.shape[2]):  # equal scores at the limit may go either way
        assert scores[0, 0, row][kept[0, 0, row]].min() >= scores[0, 0, row][~kept[0, 0, row]].max()


def test_damp_gate(mesh_device, checkpoint, hidden_states):
    x_in = hidden_states(with_decode(SHORT))[1]
    x_out = x_in + 0.5 * x_in.roll(1, dims=1)
    for cycle in range(checkpoint.cfg.loop_cycles):
        weight, bias = checkpoint.gate(cycle)
        normed = torch.nn.functional.rms_norm(x_in.float(), (x_in.shape[-1],))
        beta = torch.sigmoid(torch.nn.functional.linear(normed, weight.float(), bias.float()))
        gate = DampGate(mesh_device, weight, bias)
        a, b = to_device(x_in, mesh_device), to_device(x_out, mesh_device)
        got = to_host(gate.beta(a)).reshape(beta.shape)
        logger.info(
            f"GLM54_GATE {cycle}: beta {beta.min():.4f}..{beta.max():.4f}, worst error {(got - beta).abs().max():.5f}"
        )
        torch.testing.assert_close(got, beta, atol=2e-3, rtol=0)
        check(f"gate {cycle}", x_in.float() + beta * (x_out.float() - x_in.float()), gate.forward(a, b))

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
    DecodeInputs,
    FunctionalIndexer,
    FunctionalLayer,
    Ops,
    PrefillInputs,
    split,
)

MODEL = os.environ.get("GLM54_HF_MODEL")
DECODE = 4
SHORT = [(0, 160)]
# above index_topk tokens: in chunks on one side of it, and in chunks of which the first one has tokens on both sides
LONG = {1024: [(start, 1024) for start in range(0, 3072, 1024)], 4096: [(0, 4096), (4096, 1024)]}
# The output of a layer, the part that it adds to its input, and the state between its attention and its experts. A cycle 1
# without its 128-token window gives 0.9996 (output) and 0.998 (added, decode) on layer 26, other mistakes less.
PCC, PCC_ADDED, PCC_ATTENTION = 0.9999, 0.9995, 0.9999
# If the 8th and the 9th expert of a token are this close, the chip can choose the other one: the small error of the state after
# the attention is enough. Measured on layers 26 and 27: 131 of 2048 tokens chose another expert, at differences up to 0.0015,
# and none of the 1071 tokens above 0.002. A decode token must then agree with the reference that has these two swapped. In a
# prefill chunk, the tokens with a clear choice must pass ``PCC``, and all tokens together ``PCC_CHUNK``.
NEAR_TIE, PCC_CHUNK = 2e-3, 0.9998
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


def cache_length(steps: list[tuple[int, int]], chunk: int) -> int:
    return ttnn.core.roundup(sum(steps[-1]), chunk)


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
                reference = ReferenceLayer(cfg, layer, checkpoint.layer(layer), length)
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


def check(name: str, expected: torch.Tensor, got: ttnn.Tensor, threshold: float = PCC, rows=None) -> None:
    """``rows``: the rows of ``got`` that ``expected`` has"""
    got = rows_like(expected, got) if rows is None else to_host(got)[0][:, : len(rows)][:, rows]
    ok, pcc = comp_pcc(expected.float(), got, threshold)
    logger.info(f"GLM54_LAYER {name}: PCC {pcc}")
    assert ok, f"{name}: PCC {pcc} < {threshold}"


def rows_like(expected: torch.Tensor, got: ttnn.Tensor) -> torch.Tensor:
    """[1, S, hidden] without the fill of a short chunk"""
    return to_host(got)[0][:, : expected.shape[1]]


def load(checkpoint, layer: int) -> dict[str, torch.Tensor]:
    missing = checkpoint.missing_files(checkpoint.layer_names(layer))
    if missing:
        pytest.skip(f"layer {layer} needs {sorted(missing)}")
    return checkpoint.layer(layer)


def check_masks(step: DecodeInputs, cfg: GLM54Config, start: int) -> None:
    """The masks that the chips compute, against the tokens in the rows of the caches"""
    layout = step.layout
    age, ring = start - layout.order(), layout.ring_order(start)
    window = (ring >= 0) & (start - ring >= 0) & (start - ring < cfg.loop_swa_window)
    for mask, keep in ((step.mask, age >= 0), (step.window, window)):
        got = torch.cat([ttnn.to_torch(chip)[0, 0, 0] for chip in ttnn.get_device_tensors(mask)])
        assert torch.equal(got == 0, keep) and (got[~keep] <= -1e8).all()


def check_topk(name: str, reference: ReferenceLayer, model: FunctionalLayer, start: int) -> None:
    """The share of the reference's picks that the chip also picks, over the rows that must choose."""
    picks, k = reference.topk[0], model.cfg.index_topk  # [S, k] once a chunk ends above k tokens
    rows = [i for i in range(picks.shape[0]) if start + i >= k]
    if not rows:
        return
    parts = [ttnn.to_torch(chip)[0, 0].double() for chip in ttnn.get_device_tensors(model.selection)]
    if picks.shape[0] == 1:  # decode: a mask in the order of the cache
        own = [model.layout.order()[torch.cat(parts, dim=-1)[0] == 0]]
    else:  # prefill: lists, each chip for its own tokens
        own = torch.cat(parts, dim=0)
    shared = []
    for i in rows:
        assert len(own[i].unique()) == k and own[i].max() <= start + i
        shared.append(torch.isin(picks[i], own[i].long()).float().mean().item())
    logger.info(f"GLM54_TOPK {name}: overlap mean {sum(shared) / len(shared):.5f} min {min(shared):.5f}")
    assert sum(shared) / len(shared) >= TOPK_OVERLAP


def run_layer(device, checkpoint, layer: int, x: torch.Tensor, steps, shared=None, chunk=1024):
    """Every step and cycle of ``layer`` on both sides. ``shared``: the top-k of each step from the layer that computes it,
    (reference, chip). Returns the same for this layer, and the reference's cycle-0 output."""
    cfg, max_seq = checkpoint.cfg, cache_length(steps, chunk)
    chips = device.shape[0] * device.shape[1]
    layout = CacheLayout(chips, max_seq, block=chunk // chips)
    weights = load(checkpoint, layer)
    reference = ReferenceLayer(cfg, layer, weights, max_seq)
    model = FunctionalLayer(device, cfg, layer, weights, layout=layout)
    topk, outputs, model.keep_attention = [], [], True
    for n, (start, length) in enumerate(steps):
        kind, fill = (DecodeInputs, 0) if length == 1 else (PrefillInputs, layout.chunk - length)
        step = kind.build(device, cfg, [start] if length == 1 else start, layout)
        if length == 1:
            check_masks(step, cfg, start)
        on_chip = lambda t: to_device(torch.nn.functional.pad(t, (0, 0, 0, fill)), device)
        picks, mask = shared[n] if shared else (None, None)
        x_in = x[:, start : start + length]
        for cycle in range(cfg.loop_cycles if model.in_loop else 1):
            expected = reference.forward(x_in, start, cycle, picks)
            got = model.forward(on_chip(x_in), step, cycle, mask)
            name = f"{layer} cycle {cycle} positions {start}+{length}"
            check(name + " after attention", reference.after_attention, model.after_attention, PCC_ATTENTION)
            target, limit = expected, PCC
            if model.sparse and length == 1 and reference.expert_margin.item() < NEAR_TIE:
                match = lambda choice: comp_pcc((choice - x_in).float(), rows_like(expected, got) - x_in.float(), 0)[1]
                if match(reference.swapped) > match(expected):
                    logger.info(
                        f"GLM54_TIE {name}: margin {reference.expert_margin.item():.1e}, the chip has the swapped experts"
                    )
                    name, target = name + " swapped", reference.swapped
            elif model.sparse:
                clear = reference.expert_margin >= NEAR_TIE
                check(f"{name} {int(clear.sum())} clear", expected[:, clear], got, PCC, clear)
                limit = PCC_CHUNK
            check(name, target, got, limit)
            added = ttnn.subtract(got, on_chip(x_in), dtype=ttnn.float32)
            check(name + " added", target.float() - x_in.float(), added, PCC_ADDED)
            if cycle == 0:
                outputs.append(expected)
                check_topk(name, reference, model, start)
            x_in = expected
        topk.append((reference.topk, model.selection))
    return topk, torch.cat(outputs, dim=1)


@pytest.mark.parametrize("layer", [0, 3, 26], ids=["dense", "sparse", "loop"])
def test_layer(mesh_device, checkpoint, hidden_states, layer):
    steps = with_decode(SHORT)
    run_layer(mesh_device, checkpoint, layer, hidden_states(steps)[layer > 0], steps)


@pytest.mark.parametrize("chunk", LONG)
def test_layers_above_index_topk(mesh_device, checkpoint, hidden_states, chunk):
    if chunk > 1024 and mesh_device.get_num_devices() == 1:
        pytest.skip("the buffers of all 256 experts for such a chunk do not fit on one chip")
    steps = with_decode(LONG[chunk])
    assert sum(LONG[chunk][-1]) > checkpoint.cfg.index_topk
    topk, x = run_layer(mesh_device, checkpoint, 26, hidden_states(steps)[1], steps, chunk=chunk)
    run_layer(mesh_device, checkpoint, 27, x, steps, shared=topk, chunk=chunk)


@pytest.mark.parametrize("max_seq", [32 * 1024, 128 * 1024], ids=["32k", "128k"])
def test_best_of_all_chips(mesh_device, max_seq):
    """The selection over the chips: all scores are sent (few rows per chip) or only the best of each chip (many)."""
    indexer = FunctionalIndexer.__new__(FunctionalIndexer)  # the selection needs no weights
    Ops.__init__(indexer, mesh_device, GLM54Config(), ttnn.bfloat16, None)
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

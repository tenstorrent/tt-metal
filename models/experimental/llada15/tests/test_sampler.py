# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The on-device sampler against torch, on logits split over four chips at the production size.

``test_trajectory_matches_reference_code`` also runs the published sampler (github.com/ML-GSAI/LLaDA, generate.py). Set
LLADA_REFERENCE_DIR to a checkout of it; the test is skipped otherwise.
"""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.llada15.tt.sampler import MASK_TOKEN_ID, LLaDASampler, predict_tokens
from models.tt_dit.parallel.manager import CCLManager

VOCAB_SIZE = 126464
GEN_LENGTH = 256
NUM_DEVICES = 4
SHARD = VOCAB_SIZE // NUM_DEVICES

MIN_PCC = 0.99999
MAX_RELATIVE_RMSE = 0.005
# Eight FP32 rounding steps: the chain that assembles a probability from four shards has about that many. Expected
# values are computed in FP64, since torch's FP32 softmax over this vocabulary is itself off by about 1.5e-5.
MAX_RELATIVE_ERROR = 8 * 2.0**-23
# Largest confidence a choice may give up and still count as a tie.
TIE = 1e-6

on_four_chips = pytest.mark.parametrize(
    "mesh_device, device_params",
    [((1, NUM_DEVICES), {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 20_000_000})],
    ids=["1x4"],
    indirect=True,
)


def make_logits(seed, *, rows=GEN_LENGTH):
    """Logits with a noise floor and one boosted token per row, so probabilities cover about 0 to 1."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, VOCAB_SIZE, generator=generator) * 2.0 - 4.0
    ids = torch.randint(0, VOCAB_SIZE - 1000, (rows,), generator=generator)
    logits[torch.arange(rows), ids] = 4.0 + 14.0 * torch.rand(rows, generator=generator)
    return logits


def lowest_argmax(logits):
    """Argmax with the lowest id on ties, which torch.argmax does not promise."""
    is_max = logits == logits.max(dim=-1, keepdim=True).values
    ids = torch.arange(logits.shape[-1]).expand_as(logits)
    return torch.where(is_max, ids, logits.shape[-1]).min(dim=-1).values


def to_mesh(logits, mesh_device, dtype=ttnn.float32):
    return ttnn.from_torch(
        logits.reshape(1, 1, *logits.shape),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
    )


def from_mesh(tensor):
    """Host copy, after checking that every chip holds the same values."""
    copies = [ttnn.to_torch(t).flatten() for t in ttnn.get_device_tensors(tensor)]
    for i, copy in enumerate(copies[1:], start=1):
        assert torch.equal(copies[0], copy), f"chip {i} disagrees with chip 0"
    return copies[0]


@pytest.mark.timeout(300)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@on_four_chips
def test_predict_tokens(mesh_device, dtype):
    logits = make_logits(0)
    # Ties inside a shard, across shards, and at both ends of the vocabulary; the lowest id must win.
    for row, ids in enumerate([(5, 9), (SHARD - 1, SHARD), (0, VOCAB_SIZE - 1), (2 * SHARD + 7, 3 * SHARD + 1)]):
        logits[row, list(ids)] = 20.0
    logits[4] = 1.0  # flat row
    if dtype == ttnn.bfloat16:
        logits = logits.to(torch.bfloat16).to(torch.float32)

    expected_token = lowest_argmax(logits)
    expected = torch.softmax(logits.double(), dim=-1).gather(-1, expected_token[:, None]).flatten()

    ccl_manager = CCLManager(mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    token, probability = predict_tokens(to_mesh(logits, mesh_device, dtype), ccl_manager=ccl_manager)
    token, probability = from_mesh(token).long(), from_mesh(probability).double()

    wrong = (token != expected_token).nonzero().flatten().tolist()
    pcc = torch.corrcoef(torch.stack([expected, probability]))[0, 1].item()
    rmse = ((probability - expected).square().mean().sqrt() / expected.std()).item()
    worst = ((probability - expected).abs() / expected).max().item()
    logger.info(f"wrong ids {len(wrong)}/{GEN_LENGTH}, PCC {pcc:.9f}, RMSE/std {rmse:.3e}, worst relative {worst:.3e}")

    assert not wrong, [(r, token[r].item(), expected_token[r].item()) for r in wrong[:8]]
    assert pcc >= MIN_PCC
    assert rmse <= MAX_RELATIVE_RMSE
    assert worst <= MAX_RELATIVE_ERROR  # what choosing the same position as the reference rests on


@pytest.mark.timeout(600)
@pytest.mark.parametrize("block_length", [256, 32])
@on_four_chips
def test_trajectory_matches_reference_code(mesh_device, block_length):
    """All 256 traced steps choose the position and the token that the published sampler chooses."""
    reference_dir = os.environ.get("LLADA_REFERENCE_DIR")
    if not reference_dir:
        pytest.skip("LLADA_REFERENCE_DIR is not set")
    spec = importlib.util.spec_from_file_location("llada_generate", Path(reference_dir) / "generate.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    # Two sets of logits in turn. In the first, some positions predict the mask token with high confidence: the
    # step is then spent without unmasking anything, and the position stays masked until the second set fills it.
    pool = [make_logits(1), make_logits(2)]
    for row in (3, 40, 200):
        pool[0][row, MASK_TOKEN_ID] = 19.0

    reference_pool = [logits.double() for logits in pool]
    prompt = torch.arange(100, 104)[None]
    states = []

    def model(x, attention_mask=None):
        logits = reference_pool[len(states) % len(pool)]
        states.append(x[0, prompt.shape[1] :].clone())
        return SimpleNamespace(logits=torch.cat([torch.zeros(prompt.shape[1], VOCAB_SIZE).double(), logits])[None])

    model.device = torch.device("cpu")
    final = reference.generate(
        model, prompt, steps=GEN_LENGTH, gen_length=GEN_LENGTH, block_length=block_length, temperature=0.0
    )
    expected = torch.stack([*states[1:], final[0, prompt.shape[1] :]])

    ccl_manager = CCLManager(mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    sampler = LLaDASampler(mesh_device, ccl_manager=ccl_manager, gen_length=GEN_LENGTH)
    device_pool = [to_mesh(logits, mesh_device) for logits in pool]
    logits = to_mesh(pool[0], mesh_device)

    # Compile with another block length than the one under test: the trace must not depend on it.
    sampler.reset(block_length=64)
    sampler.step(logits)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    sampler.step(logits)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)

    sampler.reset(block_length=block_length)
    actual = []
    for step in range(GEN_LENGTH):
        ttnn.copy(device_pool[step % len(pool)], logits)
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
        actual.append(from_mesh(sampler.tokens).long())
    ttnn.release_trace(mesh_device, trace)
    actual = torch.stack(actual)

    exact = (actual == expected).all(dim=-1)
    logger.info(f"block {block_length}: {exact.sum().item()}/{GEN_LENGTH} states equal the reference")
    if not exact.all():
        step = (~exact).nonzero()[0].item()
        where = (actual[step] != expected[step]).nonzero().flatten().tolist()
        probability = torch.softmax(reference_pool[step % len(pool)], dim=-1).max(dim=-1).values
        detail = [(p, actual[step, p].item(), expected[step, p].item(), probability[p].item()) for p in where]
        raise AssertionError(f"first difference at step {step}: (position, device, reference, confidence) {detail}")


@pytest.mark.timeout(300)
@on_four_chips
def test_nearly_tied_confidences(mesh_device):
    """With near-certain predictions, whose FP32 probabilities crowd below 1, every choice is a best one or a tie."""
    logits = make_logits(3)
    rows = torch.arange(GEN_LENGTH)
    top = logits.argmax(dim=-1)
    logits[rows, top] = 22.0 + 8.0 * torch.rand(GEN_LENGTH, generator=torch.Generator().manual_seed(4))
    probability = torch.softmax(logits.double(), dim=-1).max(dim=-1).values

    ccl_manager = CCLManager(mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    sampler = LLaDASampler(mesh_device, ccl_manager=ccl_manager, gen_length=GEN_LENGTH)
    sampler.reset(block_length=GEN_LENGTH)
    device_logits = to_mesh(logits, mesh_device)

    masked = torch.ones(GEN_LENGTH, dtype=torch.bool)
    worst = 0.0
    before = torch.full((GEN_LENGTH,), MASK_TOKEN_ID)
    for step in range(GEN_LENGTH):
        sampler.step(device_logits)
        after = from_mesh(sampler.tokens).long()
        written = (after != before).nonzero().flatten()
        assert written.numel() == 1, f"step {step} wrote {written.numel()} positions"
        position = written.item()
        assert after[position] == top[position]
        worst = max(worst, (probability[masked].max() - probability[position]).item())
        masked[position] = False
        before = after
    logger.info(f"largest confidence given up by a choice: {worst:.3e}")
    assert worst <= TIE
    assert torch.equal(from_mesh(sampler.token_ids()).long(), top)


def assert_predictions(logits, mesh_device):
    """Exact ids, lowest on ties, and probabilities within MAX_RELATIVE_ERROR of FP64 torch. Returns the latter."""
    expected_token = lowest_argmax(logits)
    expected = torch.softmax(logits.double(), dim=-1).gather(-1, expected_token[:, None]).flatten()
    ccl_manager = CCLManager(mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    token, probability = predict_tokens(to_mesh(logits, mesh_device), ccl_manager=ccl_manager)
    token, probability = from_mesh(token).long(), from_mesh(probability)
    wrong = (token != expected_token).nonzero().flatten().tolist()
    worst = ((probability.double() - expected).abs() / expected).max().item()
    logger.info(f"wrong ids {len(wrong)}/{len(logits)}, worst relative {worst:.3e}")
    assert not wrong, [(r, token[r].item(), expected_token[r].item()) for r in wrong[:8]]
    assert worst <= MAX_RELATIVE_ERROR
    return probability


@pytest.mark.timeout(300)
@pytest.mark.parametrize("rows", [GEN_LENGTH, 64])
@on_four_chips
def test_ties_at_every_distance(mesh_device, rows):
    """Two to five equal maxima per row, from neighbouring columns to other tiles, cores and chips; also below zero."""
    logits = make_logits(5, rows=rows)
    generator = torch.Generator().manual_seed(6)
    distances = [1, 2, 15, 16, 17, 31, 32, 33, 64, 1000, 76 * 32, 77 * 32 + 5, SHARD - 1, SHARD, SHARD + 1, 3 * SHARD]
    for row in range(rows):
        distance = distances[row % len(distances)]
        first = torch.randint(0, VOCAB_SIZE - distance, (1,), generator=generator).item()
        others = torch.randint(first, VOCAB_SIZE, (row % 4,), generator=generator).tolist()
        logits[row, [first, first + distance, *others]] = 20.0
        if row % 3 == 0:
            logits[row] -= 50.0
    assert_predictions(logits, mesh_device)


@pytest.mark.timeout(300)
@on_four_chips
def test_near_certain_probabilities(mesh_device):
    """Peaks from 10 to 200: probabilities from under one half to exactly 1."""
    logits = make_logits(7)
    top = logits.argmax(dim=-1)
    logits[torch.arange(GEN_LENGTH), top] = torch.linspace(10.0, 200.0, GEN_LENGTH)
    probability = assert_predictions(logits, mesh_device)
    assert probability.max().item() == 1.0


@pytest.mark.timeout(300)
@on_four_chips
def test_equal_rows_get_equal_probabilities(mesh_device):
    """Bit for bit, wherever the row lies: otherwise rounding, not the order of positions, would settle such ties."""
    row = make_logits(8, rows=1)
    row[0, row[0].argmax()] = 12.0
    probability = assert_predictions(row.repeat(GEN_LENGTH, 1), mesh_device)
    assert torch.equal(probability, probability[:1].expand(GEN_LENGTH))

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""generator_vllm_engine.HYV4EngineForCausalLM over the stand-in pool model (scripted_pool.ScriptedPoolModel), the
class's methods called with the keywords the plugin's documentation names; no vLLM, no ttnn, no device. What a
request must receive is ``scripted_pool.expected(prompt, n)``: any wrong frame, stale workbench or missing table
write changes the tokens or trips the stand-in's checks. (The same class under the real ``vllm serve`` on the mock
mesh: tests/run_vllm_mock_check.sh.)

    python -m pytest -c /dev/null --noconftest -p no:cacheprovider models/experimental/hy4_preview/fused/serve/tests/test_generator_vllm_engine.py
"""

import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import (
    FRAME,
    MODEL_ARGS_ENV,
    ONE_HOT_ENV,
    HostSamplingRefused,
    HYV4EngineForCausalLM,
    keeps_logits,
)
from models.experimental.hy4_preview.fused.serve.scripted_pool import LOW, SPAN, ScriptedPoolModel, expected

# the finder of the serving loop (the plugin): a test that reaches the loop inside its body is skipped where the
# finder does not find it
PLUGIN = "models.experimental.hy4_preview.fused.serve._plugin"

CHUNK, WIDTH = 4096, 8  # a pass of the stack; frames a page-table row has


@pytest.fixture(autouse=True)
def declared_without_logits(monkeypatch):
    """The class as a launch without keep_logits imports it, whatever HY4_VLLM_MODEL_ARGS the caller has: these
    tests build models with and without logits on the one class (the declaration itself:
    test_the_class_declares_a_model_without_logits)."""
    caps = dict(HYV4EngineForCausalLM.model_capabilities, greedy_tokens_only=True)
    monkeypatch.setattr(HYV4EngineForCausalLM, "model_capabilities", caps)


class Blocks:
    """vLLM's block pool, as much of it as these tests need: ids from 1 (0 is the null block), whole blocks."""

    def __init__(self, count):
        self.free = list(range(1, count))

    def take(self, n):
        out, self.free = self.free[:n], self.free[n:]
        assert len(out) == n, "the test's pool is too small"
        return out


def make(pool=40, **model_args):
    model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=pool, **model_args)
    return HYV4EngineForCausalLM(model, 8, WIDTH * FRAME, pool), Blocks(pool)


def page(frames_by_row):
    table = torch.zeros(len(frames_by_row), WIDTH, dtype=torch.int32)
    for i, frames in enumerate(frames_by_row):
        table[i, : len(frames)] = torch.tensor(frames, dtype=torch.int32)
    return table


def rand(rng, n):
    return [LOW + rng.randrange(SPAN) for _ in range(n)]


def chunk(m, prompt, frames, slot, start, end, sampling=True):
    """One prefill step of one row: prompt[start:end]. Returns the first output id when the chunk ends the prompt."""
    final = end == len(prompt)
    out = m.prefill_forward(
        tokens=torch.tensor([prompt[:end]], dtype=torch.int32), start_pos=np.array([start]), prompt_lens=np.array([end]),
        page_table=page([frames]), kv_cache=None, empty_slots=[slot],
        sampling_params=object() if (sampling and final) else None,
        next_token_ids=torch.tensor([-1 if final else prompt[end]], dtype=torch.int64),
    )  # fmt: skip
    if not final:
        return None
    return int(out[0]) if sampling else int(out[0, 0].argmax())


def prefill(m, prompt, frames, slot, start=0, sampling=True):
    """The prompt from ``start`` in steps of one pass, as the plugin sends chunks. Returns the first output id."""
    out = None
    while start < len(prompt):
        end = min(start + CHUNK, len(prompt))
        out = chunk(m, prompt, frames, slot, start, end, sampling)
        start = end
    return out


def decode(m, rows, sampling=True):
    """One decode step. rows = {row: (frames, token, position)}. Returns {row: id}."""
    B = 8
    tokens, pos = torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)
    tables = [[] for _ in range(B)]
    for row, (frames, token, position) in rows.items():
        tokens[row, 0], pos[row], tables[row] = token, position, frames
    out = m.decode_forward(tokens=tokens, start_pos=pos, page_table=page(tables), kv_cache=None, sampling_params=object() if sampling else None)  # fmt: skip
    return {row: int(out[row]) if sampling else int(out[row, 0].argmax()) for row in rows}


def generate(m, convs, n, sampling=True):
    """convs = {row: (frames, prompt, first id)}: n - 1 more tokens for each, all rows in every step."""
    outs = {row: [first] for row, (_, _, first) in convs.items()}
    for _ in range(n - 1):
        got = decode(m, {row: (frames, outs[row][-1], len(prompt) + len(outs[row]) - 1) for row, (frames, prompt, _) in convs.items()}, sampling)  # fmt: skip
        for row, token in got.items():
            outs[row].append(token)
    return outs


def frames_for(blocks, tokens):
    return blocks.take(-(-(tokens + 64) // FRAME))


def test_a_prompt_in_chunks_then_decode():
    m, blocks = make()
    rng = random.Random(1)
    prompt = rand(rng, 20000)
    frames = frames_for(blocks, len(prompt))
    first = prefill(m, prompt, frames, slot=0)
    out = generate(m, {0: (frames, prompt, first)}, 12)[0]
    assert out == expected(prompt, 12)
    assert m.count["prefill_passes"] == 5 and m.count["copy_in"] == 0 and m.count["copy_out"] == 5
    assert m.count["first_token_passes"] == 1 and m.count["decode_passes"] == 12


def test_two_prompts_whose_chunks_alternate_share_the_workbench():
    m, blocks = make()
    rng = random.Random(2)
    a, b = rand(rng, 13000), rand(rng, 9500)
    fa, fb = frames_for(blocks, len(a)), frames_for(blocks, len(b))
    firsts, pos = {}, {"a": 0, "b": 0}
    while pos["a"] < len(a) or pos["b"] < len(b):  # one chunk of each in turn: the workbench changes hands
        for name, prompt, frames, slot in (("a", a, fa, 0), ("b", b, fb, 1)):
            if pos[name] < len(prompt):
                end = min(pos[name] + CHUNK, len(prompt))
                firsts[name] = chunk(m, prompt, frames, slot, pos[name], end)
                pos[name] = end
    outs = generate(m, {0: (fa, a, firsts["a"]), 1: (fb, b, firsts["b"])}, 10)
    assert outs[0] == expected(a, 10) and outs[1] == expected(b, 10)
    assert m.count["copy_in"] >= 3  # every return to a conversation above its first pass copies its frames in


def test_a_second_turn_over_cached_frames_and_a_fork_of_a_running_conversation():
    m, blocks = make()
    rng = random.Random(3)
    prompt = rand(rng, 20000)
    frames = frames_for(blocks, len(prompt))
    first = prefill(m, prompt, frames, slot=0)
    out = generate(m, {0: (frames, prompt, first)}, 8)[0]
    # the next turn: vLLM hits the two full frames and gives new blocks for the rest; the prefill starts at 16,384
    turn2 = prompt + out + rand(rng, 3000)
    frames2 = frames[:2] + blocks.take(2)
    first2 = prefill(m, turn2, frames2, slot=1, start=2 * FRAME)
    passes = m.count["decode_passes"]
    # ... while the first conversation generates on: two rows whose lists share frames and differ
    # (its last token has not been run yet: it is the next step's input, at the position behind the others)
    outs = generate(m, {0: (frames, prompt + out[:-1], out[-1]), 1: (frames2, turn2, first2)}, 6)
    assert outs[1] == expected(turn2, 6)
    assert outs[0] == expected(prompt, 13)[7:]
    assert m.count["split_steps"] == 5 and m.count["decode_passes"] - passes == 10  # two passes a step


def test_host_sampled_steps_get_logits_or_one_hot_logits(monkeypatch):
    """Host-sampled steps: a model with logits gives them; one without gives one-hot logits of its argmax, on a
    prefill step and (the default) on a decode step."""
    monkeypatch.delenv(ONE_HOT_ENV, raising=False)
    for keep in (True, False):
        m, blocks = make(keep_logits=keep)
        rng = random.Random(4)
        prompt = rand(rng, 5000)
        frames = frames_for(blocks, len(prompt))
        first = prefill(m, prompt, frames, slot=2, sampling=False)
        out = generate(m, {2: (frames, prompt, first)}, 6, sampling=False)[2]
        assert out == expected(prompt, 6)
        assert (m.count["logit_reads"] > 0) == keep and (m.count["onehot_steps"] > 0) == (not keep)
        assert m.count["onehot_decode_steps"] == (0 if keep else 5)


def test_a_host_sampled_decode_step_without_logits_is_answered_greedily(monkeypatch):
    """A model built without keep_logits has only its argmax. The plugin refuses at admission what needs logits
    (greedy_tokens_only); a DECODE step it still samples on the host (a request with a temperature) is answered
    with one-hot logits of the argmax: the host's draw is the greedy token, the engine lives, and the log says so
    ONCE for decode steps (and once for prefill steps, which the plugin samples on the host for greedy requests
    too when an intermediate chunk is in the step)."""
    from loguru import logger

    monkeypatch.delenv(ONE_HOT_ENV, raising=False)
    said = []
    sink = logger.add(lambda message: said.append(str(message)), level="WARNING")
    try:
        m, blocks = make()
        rng = random.Random(6)
        prompt = rand(rng, 5000)
        frames = frames_for(blocks, len(prompt))
        first = prefill(m, prompt, frames, slot=1, sampling=False)
        assert first == expected(prompt, 1)[0] and m.count["onehot_steps"] == 1 and m.count["onehot_decode_steps"] == 0
        # the step's logits as the plugin's host sampler gets them: all the weight on the model's token
        B = 8
        tokens, pos = torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)
        tokens[1, 0], pos[1] = first, len(prompt)
        tables = [[] for _ in range(B)]
        tables[1] = frames
        logits = m.decode_forward(tokens=tokens, start_pos=pos, page_table=page(tables), kv_cache=None, sampling_params=None)  # fmt: skip
        second = expected(prompt, 2)[1]
        assert int(logits[1, 0].argmax()) == second and float(logits[1, 0, second]) == 1e4
        assert int((logits[1, 0] == -1e4).sum()) == logits.shape[-1] - 1
        assert torch.softmax(logits[1, 0] / 0.8, dim=-1)[second] == 1.0  # (a temperature leaves it where it is)
        out = generate(m, {1: (frames, prompt + [first], second)}, 5, sampling=False)[1]
        assert [first] + out == expected(prompt, 6)
        assert m.count["onehot_decode_steps"] == 5 and m.count["onehot_steps"] == 6
    finally:
        logger.remove(sink)
    decode_lines = [line for line in said if "a DECODE step is sampled on the host" in line]
    prefill_lines = [line for line in said if "a PREFILL step is sampled on the host" in line]
    assert len(decode_lines) == 1 and len(prefill_lines) == 1, said
    assert "GREEDY" in decode_lines[0] and "greedy_tokens_only" in decode_lines[0] and ONE_HOT_ENV in decode_lines[0]


def test_the_strict_switch_refuses_a_host_sampled_decode_step(monkeypatch):
    """HY4_VLLM_ONE_HOT=0: a DECODE step asked on the host of a model without logits is refused by name, before
    anything of the step runs, and the class goes on serving the steps it can (under vLLM the error ends the
    engine: the launch chose that over a greedy answer). A prefill step's first token stays one-hot."""
    monkeypatch.setenv(ONE_HOT_ENV, "0")
    m, blocks = make()
    rng = random.Random(6)
    prompt = rand(rng, 5000)
    frames = frames_for(blocks, len(prompt))
    first = prefill(m, prompt, frames, slot=1, sampling=False)
    assert first == expected(prompt, 1)[0] and m.count["onehot_steps"] == 1
    before = dict(m.count)
    refused = None
    try:
        decode(m, {1: (frames, first, len(prompt))}, sampling=False)
    except HostSamplingRefused as error:
        refused = str(error)
    assert refused is not None and "keep_logits" in refused and ONE_HOT_ENV in refused, refused
    assert dict(m.count) == before, "the refused step ran nothing and counted nothing"
    out = generate(m, {1: (frames, prompt, first)}, 6)[1]  # (the same request, sampled on the device: the argmax)
    assert out == expected(prompt, 6)
    # a model with logits serves the same step
    m, blocks = make(keep_logits=True)
    frames = frames_for(blocks, len(prompt))
    first = prefill(m, prompt, frames, slot=1, sampling=False)
    assert generate(m, {1: (frames, prompt, first)}, 6, sampling=False)[1] == expected(prompt, 6)


def test_the_class_declares_a_model_without_logits(monkeypatch):
    """``greedy_tokens_only`` is what the plugin's admission goes by, and the plugin reads the CLASS before the
    model exists: the declaration follows keep_logits in the launch's model arguments (default True so standard
    vllm-tt-plugin serves real logits), and the model that is built is held against it."""
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    assert keeps_logits() is True
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"layers": 78, "keep_logits": false}')
    assert keeps_logits() is False
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"layers": 78, "keep_logits": true}')
    assert keeps_logits() is True
    # the class as a launch's process imports it (the topup class copies the same declaration)
    code = (
        "from models.experimental.hy4_preview.fused.serve.generator_vllm_topup import HYV4EngineTopUp as T; "
        "from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import HYV4EngineForCausalLM as E; "
        "print('declared', E.model_capabilities['greedy_tokens_only'], T.model_capabilities['greedy_tokens_only'])"
    )
    for args, want in (
        ('{"layers": 78, "keep_logits": false}', "declared True True"),
        ('{"layers": 78}', "declared False False"),
        ('{"keep_logits": true}', "declared False False"),
    ):
        # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
        # bearer:disable python_lang_os_command_injection
        run = subprocess.run(
            [sys.executable, "-c", code], env=dict(os.environ, **{MODEL_ARGS_ENV: args}), capture_output=True, text=True
        )
        assert want in run.stdout, (args, run.stdout[-300:], run.stderr[-600:])
    declared = HYV4EngineForCausalLM.model_capabilities
    # a launch without keep_logits
    monkeypatch.setattr(HYV4EngineForCausalLM, "model_capabilities", dict(declared, greedy_tokens_only=True))
    m, _ = make()
    assert m.model_capabilities["greedy_tokens_only"] is True and not m.supports_logits
    # a launch with keep_logits
    monkeypatch.setattr(HYV4EngineForCausalLM, "model_capabilities", dict(declared, greedy_tokens_only=False))
    m, _ = make(keep_logits=True)
    assert m.model_capabilities["greedy_tokens_only"] is False and m.supports_logits
    refused = None
    try:
        make()
    except ValueError as error:
        refused = str(error)
    assert refused is not None and "declared a model with logits" in refused, refused


def test_a_prefill_step_of_two_short_prompts_and_an_intermediate_chunk():
    m, blocks = make()
    rng = random.Random(5)
    a, b, c = rand(rng, 900), rand(rng, 1500), rand(rng, 9000)
    fa, fb, fc = (frames_for(blocks, len(p)) for p in (a, b, c))
    T = max(len(a), len(b))
    tokens = torch.zeros(2, T, dtype=torch.int32)
    tokens[0, : len(a)], tokens[1, : len(b)] = torch.tensor(a), torch.tensor(b)
    out = m.prefill_forward(
        tokens=tokens, start_pos=np.array([0, 0]), prompt_lens=np.array([len(a), len(b)]), page_table=page([fa, fb]),
        kv_cache=None, empty_slots=[3, 5], sampling_params=object(), next_token_ids=torch.tensor([-1, -1]),
    )  # fmt: skip
    assert [int(v) for v in out] == [expected(a, 1)[0], expected(b, 1)[0]]
    # an intermediate chunk alone: host-sampled by the plugin, its output is not read
    out = m.prefill_forward(
        tokens=torch.tensor([c[:CHUNK]], dtype=torch.int32), start_pos=np.array([0]), prompt_lens=np.array([CHUNK]),
        page_table=page([fc]), kv_cache=None, empty_slots=[0], next_token_ids=torch.tensor([c[CHUNK]]),
    )  # fmt: skip
    assert tuple(out.shape) == (1, 1, 120832)
    first = prefill(m, c, fc, slot=0, start=CHUNK)
    outs = generate(m, {3: (fa, a, expected(a, 1)[0]), 5: (fb, b, expected(b, 1)[0]), 0: (fc, c, first)}, 5)
    assert outs[3] == expected(a, 5) and outs[5] == expected(b, 5) and outs[0] == expected(c, 5)


def test_verify_blocks_through_the_speculative_contract():
    pytest.importorskip(
        PLUGIN, exc_type=ImportError
    )  # (the finder first: it puts a checkout of the plugin on the path)
    spec = pytest.importorskip("vllm_tt_plugin.spec_decode")
    K = 3
    m, blocks = make(draft_steps=2)
    rng = random.Random(6)
    prompts = {0: rand(rng, 5000), 1: rand(rng, 700)}
    frames = {row: frames_for(blocks, len(p)) for row, p in prompts.items()}
    done = {row: [prefill(m, p, frames[row], slot=row)] for row, p in prompts.items()}
    drafts = {row: [] for row in prompts}
    steps = 0
    while min(len(v) for v in done.values()) < 40:
        B = 8
        tokens = torch.full((B, 1 + K), spec.PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        pos = torch.full((B, 1 + K), -1, dtype=torch.int32)
        valid, tables = torch.zeros(B, dtype=torch.int32), [[] for _ in range(B)]
        tokens[:, 0] = 0
        for row, p in prompts.items():
            at = len(p) + len(done[row]) - 1
            tokens[row, 0], tables[row], valid[row] = done[row][-1], frames[row], len(drafts[row])
            pos[row, : 1 + len(drafts[row])] = torch.arange(at, at + 1 + len(drafts[row]), dtype=torch.int32)
            if drafts[row]:
                tokens[row, 1 : 1 + len(drafts[row])] = torch.tensor(drafts[row], dtype=torch.int32)
        out = m.decode_forward(tokens=tokens, start_pos=pos, page_table=page(tables), kv_cache=None, spec_mode="fused_sample", num_valid_drafts=valid, accepted_counts=torch.ones(B, dtype=torch.int32))  # fmt: skip
        assert isinstance(out, spec.VerifyOutput) and out.spec_mode == "fused_sample"
        committed = torch.full((B, 1 + K), spec.PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        where = torch.full((B, 1 + K), -1, dtype=torch.int32)
        for row, p in prompts.items():
            c = int(out.accepted_counts[row])
            took = [int(v) for v in out.accepted_token_ids[row, :c]]
            assert 1 <= c <= 1 + len(drafts[row]) and took[: c - 1] == drafts[row][: c - 1]
            at = len(p) + len(done[row]) - 1
            done[row] += took
            committed[row, :c] = torch.tensor(took, dtype=torch.int32)
            where[row] = torch.arange(at + 1, at + 2 + K, dtype=torch.int32)
        proposal = m.propose_draft_tokens(K, committed, where, out.accepted_counts)
        for row in prompts:
            drafts[row] = [int(v) for v in proposal.draft_token_ids[row, : int(proposal.num_valid[row])]]
        steps += 1
    for row, p in prompts.items():
        assert done[row] == expected(p, len(done[row]))
    assert steps < 30 and m.blocks.get(4, 0) > 0  # two conversations on eight rows: blocks of up to four rows
    assert m.count["tokens_committed"] > m.count["decode_steps"] * 2


def test_a_blocks_start_is_the_requests_first_decode_position():
    """The draft form's range (DecodeModel.set_draft_starts): every block of a request carries ``start`` = n - 1 of
    its prompt of n tokens, the position of the plain pass that made its first token (the MTP layer's first entry):
    through block passes, a host-sampled (plain) step between them, a move to another slot, and for a second turn
    over the first one's frames (whose entries end below the new start). The stand-in checks the range itself."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (blocks: the class deals rows with the serving loop's rule)
    m, blocks = make(draft_steps=2)
    seen, inner = [], m.model.decode_blocks
    m.model.decode_blocks = lambda bs: seen.extend((b.rows[0], b.start, b.position) for b in bs) or inner(bs)
    rng = random.Random(11)
    a, b = rand(rng, 9000), rand(rng, 300)
    fa, fb = frames_for(blocks, len(a)), frames_for(blocks, len(b))
    outs = {0: [prefill(m, a, fa, slot=0)], 1: [prefill(m, b, fb, slot=1)]}
    convs = {0: (fa, a), 1: (fb, b)}

    def step(rows, sampling=True, remap=None):
        B = 8
        tokens, pos = torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32)
        tables = [[] for _ in range(B)]
        for row, key in rows.items():
            frames, prompt = convs[key]
            tokens[row, 0], pos[row], tables[row] = outs[key][-1], len(prompt) + len(outs[key]) - 1, frames
        out = m.decode_forward(tokens=tokens, start_pos=pos, page_table=page(tables), kv_cache=None, sampling_params=object() if sampling else None, slot_remap=remap)  # fmt: skip
        for row, key in rows.items():
            outs[key].append(int(out[row]) if sampling else int(out[row, 0].argmax()))

    for _ in range(3):
        step({0: 0, 1: 1})
    step({0: 0, 1: 1}, sampling=False)  # a plain pass: the layer's entries go on through it
    for _ in range(3):
        step({0: 0, 1: 1})
    assert {(row, start) for row, start, _ in seen} == {(0, len(a) - 1), (1, len(b) - 1)}
    del seen[:]
    remap = torch.tensor([1, 0, 2, 3, 4, 5, 6, 7], dtype=torch.int32)  # b's request moves to slot 0, a's to slot 1
    step({0: 1, 1: 0}, remap=remap)
    step({0: 1, 1: 0})
    assert {(row, start) for row, start, _ in seen} == {(0, len(b) - 1), (1, len(a) - 1)}
    assert outs[0] == expected(a, len(outs[0])) and outs[1] == expected(b, len(outs[1]))
    # the second turn of b: its prompt holds the first turn's output; the start is the new prompt's last position
    del seen[:]
    turn2 = b + outs[1] + rand(rng, 50)
    m.release_request(0)
    first = prefill(m, turn2, fb, slot=2)
    convs[2], outs[2] = (fb, turn2), [first]
    for _ in range(3):
        step({2: 2})
    assert {start for _, start, _ in seen} == {len(turn2) - 1} and outs[2] == expected(turn2, len(outs[2]))
    assert m.model.ranges_checked >= 10
    # ... and the stand-in refuses a start below it (the fill would read entries no decode pass of the request made)
    from models.experimental.hy4_preview.fused.serve.engine import Block

    position = len(turn2) + len(outs[2]) - 1
    with pytest.raises(  # allow-pytest.raises: host-side check
        AssertionError, match="has no entry of this conversation"
    ):  # allow-pytest.raises: host-side check
        inner([Block((2,), outs[2][-1], position, (), 1, len(b) + len(outs[1]))])


def test_the_lower_half_of_a_freed_frame_is_copied_instead_of_prefilled_again():
    """generator_vllm_topup.HYV4EngineTopUp: a second turn whose prefix ends in the UPPER half of the stored
    conversation's last frame: vLLM's hit is the full frames below; the pass over the lower half is a pool copy."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_topup import HYV4EngineTopUp

    model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40)
    m, blocks = HYV4EngineTopUp(model, 8, WIDTH * FRAME, 40), Blocks(40)
    rng = random.Random(7)
    prompt = rand(rng, 2 * FRAME + 5000)  # ends in the upper half of its third frame
    frames = frames_for(blocks, len(prompt))
    first = prefill(m, prompt, frames, slot=0)
    out = generate(m, {0: (frames, prompt, first)}, 8)[0]
    assert out == expected(prompt, 8)
    passes = m.count["prefill_passes"]
    turn2 = prompt + rand(rng, 2000)  # (the recorded text of a replayed conversation, not what was generated)
    frames2 = frames[:2] + blocks.take(2)  # vLLM: the two full frames hit, new blocks behind them
    first2 = prefill(m, turn2, frames2, slot=1, start=2 * FRAME)
    assert generate(m, {1: (frames2, turn2, first2)}, 8)[1] == expected(turn2, 8)
    assert m.count["topups"] == 1 and model.calls["copy_pool"] == 1
    assert m.count["prefill_passes"] - passes == 1  # [20,480, 23,384) only; without the copy: two passes
    # a conversation that differs inside that half is prefilled: its digest is not on record
    other = prompt[: 2 * FRAME + 100] + rand(rng, 6000)
    frames3 = frames[:2] + blocks.take(2)
    first3 = prefill(m, other, frames3, slot=2, start=2 * FRAME)
    assert generate(m, {2: (frames3, other, first3)}, 5)[2] == expected(other, 5)
    assert m.count["topups"] == 1
    # the first conversation generated on below the middle of a NEW frame: that frame's record, if any, is void
    long = rand(rng, 3 * FRAME + 4096 + 50)
    frames4 = blocks.take(5)
    first4 = prefill(m, long, frames4, slot=3)
    out4 = generate(m, {3: (frames4, long, first4)}, 4)[3]
    again = long + rand(rng, 300)
    frames5 = frames4[:3] + blocks.take(2)
    first5 = prefill(m, again, frames5, slot=4, start=3 * FRAME)
    assert generate(m, {4: (frames5, again, first5)}, 4)[4] == expected(again, 4) and out4 == expected(long, 4)
    assert m.count["topups"] == 2


def test_the_free_rows_go_to_the_youngest_conversations():
    """The row rule (policy.deal_rows with the loop's rule "young"): six conversations on eight rows, blocks of two:
    the two free rows go to the two requests with the fewest tokens so far, and stay until the live rows change."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the class deals rows with the serving loop's own rule)
    m, _ = make(draft_steps=0)
    live, generated = [0, 1, 2, 3, 4, 5], [500, 3, 900, 40, 7, 1000]
    m._deal(live, generated)
    assert {row: len(extra) for row, extra in m._extra.items()} == {0: 0, 1: 1, 2: 0, 3: 0, 4: 1, 5: 0}
    assert sorted(m._extra[1] + m._extra[4]) == [6, 7]
    m._deal(live, [0, 9000, 0, 0, 9000, 0])  # the same live rows: no new deal (no table write)
    assert len(m._extra[1]) == 1 and len(m._extra[4]) == 1
    m._deal([0, 1, 2], [500, 3, 900])  # three left: every one gets its second row
    assert {row: len(extra) for row, extra in m._extra.items()} == {0: 1, 1: 1, 2: 1}
    wide, _ = make(draft_steps=2)  # blocks of up to four rows: the youngest is dealt first, and deepest
    wide._deal([0, 1], [2000, 5])
    assert len(wide._extra[1]) == 3 and 1 <= len(wide._extra[0]) <= 3


def test_the_short_rule_deals_what_the_serving_loop_deals():
    """With the requests' output limits known the class deals by the loop's rule "short": for random sets of
    decoding requests its rows equal scheduler.Scheduler._layout's (the loop's own method on its own requests)."""
    pytest.importorskip(PLUGIN, exc_type=ImportError)  # (the class deals rows with the serving loop's own rule)
    from models.experimental.hy4_preview.fused.serve.config import ACCEPT_HIST

    hist = ACCEPT_HIST["prefilled"]
    from models.experimental.hy4_preview.fused.serve.vllm_check_deal import loop_widths

    rng, differ = random.Random(8), 0
    for case in range(60):
        block_max = rng.choice((2, 4))
        m, _ = make(draft_steps=block_max - 2)
        users = rng.randint(1, 8)
        live = sorted(rng.sample(range(8), users))
        limits = [rng.choice((16, 40, 150, 600, 4000)) + rng.randrange(8) for _ in live]
        generated = [rng.randrange(1, limit) for limit in limits]
        m._turn = rotate = rng.randrange(20)
        m._deal(live, generated, limits)
        width = [1 + len(m._extra[row]) for row in live]
        assert m.deals["short"] == 1 and sum(width) <= 8
        # (the class's defaults: the gains of the acceptance behind a prefilled prompt, no cost for a pass with drafts)
        assert width == loop_widths(limits, generated, block_max, rotate, 0.0, hist=hist), (case, limits, generated)
        differ += width != loop_widths(limits, generated, block_max, rotate, 0.0, rule="young", hist=hist)
        rows = [row for extra in m._extra.values() for row in extra]
        assert len(set(rows)) == len(rows) and not set(rows) & set(live)
    assert differ > 5  # (the rule matters: "young" would deal other rows in many of the cases)


def test_the_output_budgets_reach_the_deal_and_cut_a_block():
    """decode_forward(output_budgets=) (the plugin's decode_output_budgets): the limit of a request is its budget
    plus the tokens it has; the request with the smaller limit gets the spare rows; a block is no wider than the
    tokens its request may still take; without the keyword the rule is "young"."""
    pytest.importorskip(
        PLUGIN, exc_type=ImportError
    )  # (the finder first: it puts a checkout of the plugin on the path)
    spec = pytest.importorskip("vllm_tt_plugin.spec_decode")
    assert HYV4EngineForCausalLM.model_capabilities["decode_output_budgets"] is True
    K = 1
    m, blocks = make(draft_steps=0)
    rng = random.Random(9)
    prompts = {row: rand(rng, 400 + 50 * row) for row in range(7)}  # seven conversations: one spare row
    limits = {row: 900 for row in prompts}
    limits[4] = 12  # the short one
    frames = {row: frames_for(blocks, len(p)) for row, p in prompts.items()}
    done = {row: [prefill(m, p, frames[row], slot=row)] for row, p in prompts.items()}
    drafts = {row: [] for row in prompts}

    def step(with_budgets=True):
        B = 8
        tokens = torch.full((B, 1 + K), spec.PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        pos = torch.full((B, 1 + K), -1, dtype=torch.int32)
        valid, tables, budgets = (
            torch.zeros(B, dtype=torch.int32),
            [[] for _ in range(B)],
            torch.full((B,), -1, dtype=torch.int32),
        )
        tokens[:, 0] = 0
        for row, p in prompts.items():
            at = len(p) + len(done[row]) - 1
            tokens[row, 0], tables[row], valid[row] = done[row][-1], frames[row], len(drafts[row])
            pos[row, : 1 + len(drafts[row])] = torch.arange(at, at + 1 + len(drafts[row]), dtype=torch.int32)
            budgets[row] = limits[row] - len(done[row])
            if drafts[row]:
                tokens[row, 1 : 1 + len(drafts[row])] = torch.tensor(drafts[row], dtype=torch.int32)
        extra = {"output_budgets": budgets} if with_budgets else {}
        out = m.decode_forward(tokens=tokens, start_pos=pos, page_table=page(tables), kv_cache=None, spec_mode="fused_sample", num_valid_drafts=valid, accepted_counts=torch.ones(B, dtype=torch.int32), **extra)  # fmt: skip
        committed = torch.full((B, 1 + K), spec.PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        where = torch.full((B, 1 + K), -1, dtype=torch.int32)
        for row, p in prompts.items():
            c = int(out.accepted_counts[row])
            at = len(p) + len(done[row]) - 1
            took = [int(v) for v in out.accepted_token_ids[row, :c]]
            done[row] += took
            committed[row, :c] = torch.tensor(took, dtype=torch.int32)
            where[row] = torch.arange(at + 1, at + 2 + K, dtype=torch.int32)
        proposal = m.propose_draft_tokens(K, committed, where, out.accepted_counts)
        for row in prompts:
            drafts[row] = [int(v) for v in proposal.draft_token_ids[row, : int(proposal.num_valid[row])]]

    step()
    assert m.deals == {"short": 1, "young": 0, "equal": 0}
    assert {row: len(extra) for row, extra in m._extra.items()} == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0}
    while len(done[4]) < limits[4]:
        before = len(done[4])
        step()
        assert len(done[4]) - before <= limits[4] - before  # never past its limit
    assert len(done[4]) == limits[4] and done[4] == expected(prompts[4], limits[4])
    assert m.blocks.get(2, 0) >= 3  # the short request ran in blocks of two
    for row, p in prompts.items():
        assert done[row] == expected(p, len(done[row]))
    # the same class under a plugin that passes no budgets: the rule "young"
    m._dealt = None
    step(with_budgets=False)
    assert m.deals["young"] == 1


@pytest.mark.parametrize("prompt_len", [1, 5000, FRAME, FRAME + 1, 20000])
def test_decode_side_one_token_tail_prefill_bypasses_prefill_stack(prompt_len):
    """D-side disaggregated prefill arrives with start == end - 1 at arbitrary N - 1 after RDMA loaded [0, N - 1)."""
    m, blocks = make()
    rng = random.Random(100 + prompt_len)
    prompt = rand(rng, prompt_len)
    frames = frames_for(blocks, len(prompt))
    # Simulate P's RDMA transfer having populated [0, prompt_len - 1) in D's pool frames.
    for pos, tok in enumerate(prompt[:-1]):
        m.model.pool[frames[pos // FRAME]][pos % FRAME] = tok
    m.note_kv_blocks_loaded(frames)

    first = chunk(m, prompt, frames, slot=0, start=prompt_len - 1, end=prompt_len)
    out = generate(m, {0: (frames, prompt, first)}, 6)[0]
    assert out == expected(prompt, 6)
    assert m.count["prefill_passes"] == 0 and m.count["copy_in"] == 0 and m.count["copy_out"] == 0
    assert m.count["first_token_passes"] == 1


def test_note_kv_blocks_loaded_invalidates_workbench_after_failed_load_and_rdma_reuse():
    """Failed load -> local prefill caches frame f in _bench -> RDMA overwrites f -> later local prefill copies in f."""
    m, blocks = make()
    rng = random.Random(202)
    prompt_a = rand(rng, 9000)
    prompt_b = rand(rng, 12000)
    frames = frames_for(blocks, len(prompt_b))

    # 1. Local prefill of prompt A (e.g. after a failed load on D): caches frame frames[0] in _bench[0].
    prefill(m, prompt_a, frames, slot=0)
    assert m._bench[0] == (frames[0], m._version[frames[0]])

    # 2. vLLM frees frames[0] and RDMA loads prompt B's first 8,192 tokens directly into frames[0].
    for pos in range(FRAME):
        m.model.pool[frames[0]][pos] = prompt_b[pos]
    m.note_kv_blocks_loaded([frames[0]])

    # 3. A subsequent local prefill starting at FRAME must copy_in frames[0] instead of reading prompt A from _bench[0].
    copy_in_before = m.count["copy_in"]
    first_b = prefill(m, prompt_b, frames, slot=1, start=FRAME)
    assert m.count["copy_in"] == copy_in_before + 1
    out_b = generate(m, {1: (frames, prompt_b, first_b)}, 6)[1]
    assert out_b == expected(prompt_b, 6)


def test_allocate_kv_cache_and_get_kv_transfer_layout_with_frame_major_pool(expect_error):
    """Option A: one logical layer carrying frame-major latent (78L) and index (21L) pool tensors across 32 chips."""
    from types import SimpleNamespace

    from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames

    class FakeTensor:
        def __init__(self, chips=32):
            self._chips = chips

        def device(self):
            return SimpleNamespace(get_num_devices=lambda: self._chips)

    pool_frames = 16
    lat_store = kv_frames.Store(kv_frames.LATENT, pool_frames, 1)
    idx_store = kv_frames.Store(kv_frames.INDEX, pool_frames, 1)
    lat_tensor, idx_tensor = FakeTensor(32), FakeTensor(32)
    model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=pool_frames)
    model.pool = [(lat_tensor, lat_store), (idx_tensor, idx_store)]
    engine = HYV4EngineForCausalLM(model, 8, WIDTH * FRAME, pool_frames)

    allocated = engine.allocate_kv_cache((pool_frames, 1, FRAME, 576), torch.bfloat16, 78)
    assert allocated == (lat_tensor, idx_tensor)

    kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["model.hy4.kv_pool"])])
    layout = engine.get_kv_transfer_layout(allocated, kv_cache_config)
    assert list(layout) == ["model.hy4.kv_pool"]
    (lat_part, idx_part) = layout["model.hy4.kv_pool"]
    assert lat_part == (lat_tensor, 14_057_472, tuple((i,) for i in range(32)))
    assert idx_part == (idx_tensor, 731_136, tuple((i,) for i in range(32)))

    # Slot-major index store (cap > 1) must be refused loudly.
    slot_major_idx = kv_frames.Store(kv_frames.INDEX, 2, 8)
    model.pool = [(lat_tensor, lat_store), (idx_tensor, slot_major_idx)]
    with expect_error(ValueError, "frame-major index pool"):
        engine.get_kv_transfer_layout(allocated, kv_cache_config)


def test_get_kv_cache_spec_declares_single_mla_logical_layer(expect_error):
    """Option A: one logical MLAAttentionSpec layer for the packed frame-major pool."""
    from types import SimpleNamespace

    vllm_kv = pytest.importorskip("vllm.v1.kv_cache_interface")
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=FRAME, cache_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, get_head_size=lambda: 576),
    )
    spec_map = HYV4EngineForCausalLM.get_kv_cache_spec(vllm_config)
    assert list(spec_map) == ["model.hy4.kv_pool"]
    spec = spec_map["model.hy4.kv_pool"]
    assert isinstance(spec, vllm_kv.MLAAttentionSpec)
    assert spec.block_size == FRAME and spec.num_kv_heads == 1 and spec.head_size == 576

    bad_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, get_head_size=lambda: 576),
    )
    with expect_error(ValueError, "8192"):
        HYV4EngineForCausalLM.get_kv_cache_spec(bad_config)


def test_default_initialize_enables_real_logits_and_keeps_auto_key_slots(monkeypatch, expect_error):
    """initialize_vllm_model defaults keep_logits=True and leaves key_slots unset (PrefillDecodeModel 'auto')."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import MODEL_ENV, POOL_ENV

    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    monkeypatch.delenv("HY4_KEY_SLOTS", raising=False)
    monkeypatch.delenv(ONE_HOT_ENV, raising=False)
    monkeypatch.setenv(MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel.on_mesh")
    monkeypatch.setenv(POOL_ENV, "40")
    monkeypatch.setattr(
        HYV4EngineForCausalLM,
        "model_capabilities",
        dict(HYV4EngineForCausalLM.model_capabilities, greedy_tokens_only=False),
    )

    eng = HYV4EngineForCausalLM.initialize_vllm_model(
        hf_config=None, mesh_device=None, max_batch_size=8, max_seq_len=WIDTH * FRAME
    )
    assert eng.supports_logits is True
    assert "key_slots" not in eng.model.ignored
    # Host-sampled prefill returns real logits (10.0 vs 9.0 in ScriptedPoolModel), not synthetic +1e4/-1e4.
    prompt = rand(random.Random(303), 100)
    frames = [1]
    logits = eng.prefill_forward(
        tokens=torch.tensor([prompt], dtype=torch.int32),
        start_pos=np.array([0]),
        prompt_lens=np.array([len(prompt)]),
        page_table=page([frames]),
        empty_slots=[0],
        sampling_params=None,
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    top2 = torch.topk(torch.log_softmax(logits[0, 0], dim=-1), 2).values.tolist()
    assert top2[0] > -5.0 and top2[1] > -5.0 and abs((top2[0] - top2[1]) - 1.0) < 1e-4

    # Explicit keep_logits=False without vllm_tt_plugin.hy4 is refused even with HY4_VLLM_ONE_HOT=1.
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"keep_logits": false}')
    monkeypatch.setenv(ONE_HOT_ENV, "1")
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )
    with expect_error(ValueError, "keep_logits=False"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            hf_config=None, mesh_device=None, max_batch_size=8, max_seq_len=WIDTH * FRAME
        )

    # Device-sampled logprobs=0 (enable_log_probs=[True]) returns (token_ids, sampled_logprobs) on prefill and decode.
    from types import SimpleNamespace

    sp = SimpleNamespace(enable_log_probs=[True])
    pf_out = eng.prefill_forward(
        tokens=torch.tensor([prompt], dtype=torch.int32),
        start_pos=np.array([0]),
        prompt_lens=np.array([len(prompt)]),
        page_table=page([frames]),
        empty_slots=[0],
        sampling_params=sp,
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    assert isinstance(pf_out, tuple) and len(pf_out) == 2
    pf_ids, pf_lp = pf_out
    assert int(pf_ids[0]) == expected(prompt, 1)[0]
    assert abs(float(pf_lp[0]) - top2[0]) < 1e-4

    B = 8
    dec_tokens = torch.zeros(B, 1, dtype=torch.int32)
    dec_pos = torch.full((B,), -1, dtype=torch.int32)
    dec_tokens[0, 0], dec_pos[0] = int(pf_ids[0]), len(prompt)
    dec_tables = [[] for _ in range(B)]
    dec_tables[0] = frames
    dec_out = eng.decode_forward(
        tokens=dec_tokens,
        start_pos=dec_pos,
        page_table=page(dec_tables),
        sampling_params=SimpleNamespace(enable_log_probs=[True] + [False] * (B - 1)),
    )
    assert isinstance(dec_out, tuple) and len(dec_out) == 2
    dec_ids, dec_lp = dec_out
    assert int(dec_ids[0]) == expected(prompt, 2)[1]
    assert abs(float(dec_lp[0]) - top2[0]) < 1e-4


def test_initialize_checks_draft_steps_before_build_and_closes_on_init_failure(monkeypatch, expect_error):
    """draft_steps fails before factory runs; if __init__ raises after build, model.close() runs."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import MODEL_ENV, POOL_ENV

    built = []

    def tracking_factory(mesh_device, **kw):
        m = ScriptedPoolModel(mesh_device=mesh_device, **kw)
        built.append(m)
        return m

    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.scripted_pool.ScriptedPoolModel.on_mesh",
        staticmethod(tracking_factory),
    )
    monkeypatch.setenv(MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel.on_mesh")
    monkeypatch.setenv(POOL_ENV, "40")
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )

    # 1. draft_steps=0 fails BEFORE factory is called.
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"draft_steps": 0}')
    with expect_error(RuntimeError, "vllm_tt_plugin.hy4"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            hf_config=None, mesh_device=None, max_batch_size=8, max_seq_len=WIDTH * FRAME
        )
    assert len(built) == 0

    # 2. If __init__ fails after factory constructs the model (e.g. max_batch_size > 8), close() runs.
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    with expect_error(AssertionError, "max-num-seqs"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            hf_config=None, mesh_device=None, max_batch_size=16, max_seq_len=WIDTH * FRAME
        )
    assert len(built) == 1 and built[0].closed == 1


def test_get_prefill_chunk_alignment_tracks_configured_grid(monkeypatch, expect_error):
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    monkeypatch.delenv("HY4_PREFILL_SHORT", raising=False)
    monkeypatch.delenv("HY4_PREFILL_LONG", raising=False)
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 4096
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"prefill_grid": 512}')
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 512
    # prefill_short with prefill_long=False or 0 (and via env vars).
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"prefill_long": false, "prefill_short": 1024}')
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 1024
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"prefill_long": 0, "prefill_short": "1024,2048"}')
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 2048
    # A model whose real prefill_grid does not divide the declared alignment fails at __init__.
    with expect_error(ValueError, "2048.*4096"):
        make()
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    monkeypatch.setenv("HY4_PREFILL_SHORT", "1024")
    monkeypatch.setenv("HY4_PREFILL_LONG", "0")
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 1024


def test_draft_steps_rejected_without_hy4_fork(monkeypatch, expect_error):
    """Draft builds fail loudly at spec_plan / __init__ when vllm_tt_plugin.hy4 is absent."""
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"draft_steps": 0}')
    with expect_error(RuntimeError, "vllm_tt_plugin.hy4"):
        make(draft_steps=0)
    spec_mod = pytest.importorskip("vllm_tt_plugin.spec_decode")
    plan = HYV4EngineForCausalLM.spec_plan(None, max_num_seqs=8, requested_k=1)
    assert isinstance(plan, spec_mod.SpecReject) and "vllm_tt_plugin.hy4" in plan.reason


def test_note_kv_blocks_loaded_none_invalidates_workbench_conservatively():
    """Custom connectors passing None invalidate _bench so reused frames copy in fresh pool data."""
    m, blocks = make()
    rng = random.Random(404)
    prompt_a = rand(rng, 9000)
    prompt_b = rand(rng, 12000)
    frames = frames_for(blocks, len(prompt_b))

    prefill(m, prompt_a, frames, slot=0)
    assert 0 in m._bench

    for pos in range(FRAME):
        m.model.pool[frames[0]][pos] = prompt_b[pos]
    m.note_kv_blocks_loaded(None)
    assert m._bench == {}

    copy_in_before = m.count["copy_in"]
    first_b = prefill(m, prompt_b, frames, slot=1, start=FRAME)
    assert m.count["copy_in"] == copy_in_before + 1
    assert generate(m, {1: (frames, prompt_b, first_b)}, 6)[1] == expected(prompt_b, 6)


def test_topup_note_kv_blocks_loaded_invalidates_recorded_halves():
    """HYV4EngineTopUp must not copy a lower half that an external KV connector overwrote."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_topup import HYV4EngineTopUp

    model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40)
    m = HYV4EngineTopUp(model, 8, WIDTH * FRAME, 40)
    blocks = Blocks(40)
    rng = random.Random(505)
    prompt_a = rand(rng, 5000)
    prompt_b = rand(rng, 5000)
    frames = frames_for(blocks, len(prompt_a))

    # 1. Local prefill of prompt A records lower half of frames[0].
    prefill(m, prompt_a, frames, slot=0)
    assert m.count["halves_recorded"] == 1 and m.count["topups"] == 0

    # 2. External KV connector overwrites frames[0] with prompt B's tokens.
    for pos in range(len(prompt_b)):
        model.pool[frames[0]][pos] = prompt_b[pos]
    m.note_kv_blocks_loaded([frames[0]])

    # 3. Prompt C sharing prompt A's first 4,096 tokens must run the prefill stack, NOT top up from frames[0].
    prompt_c = prompt_a[:CHUNK] + rand(rng, 900)
    frames_c = blocks.take(1)
    passes_before = m.count["prefill_passes"]
    first_c = prefill(m, prompt_c, frames_c, slot=1)
    assert m.count["topups"] == 0 and m.count["prefill_passes"] > passes_before
    assert generate(m, {1: (frames_c, prompt_c, first_c)}, 6)[1] == expected(prompt_c, 6)

    # 4. Conservative None invalidation clears _halves completely.
    assert len(m._halves) > 0
    m.note_kv_blocks_loaded(None)
    assert len(m._halves) == 0


@pytest.mark.parametrize(
    "args, requested, want",
    [
        ({}, 3, None),  # (no drafts: refused, as before)
        ({"layers": 78, "shared_layers": [1, 2]}, 3, None),
        ({"draft_steps": 2}, 3, 3),  # (the MTP form: 1 + draft_steps, as before)
        ({"draft_steps": 2}, 5, 3),
        ({"draft_steps": 0}, 4, 1),
        ({"draft_steps": 2, "dfly2": "bf16"}, 6, 3),  # (draft_steps decides: the MTP path unchanged)
        ({"dfly2": "bf16"}, 6, 6),  # (the DFly2 form: up to plan.MAX_WIDTH - 1 = 6 drafts)
        ({"dfly2": "bfp8"}, 9, 6),
        ({"dfly2": "bf16"}, 2, 2),
        ({"dfly2": "bf16", "block_max": 4}, 6, 3),  # (BoardEngine's cap)
        ({"dfly2": "bf16", "block_max": 1}, 6, None),
        ({"dfly2": None}, 3, None),
    ],
)
def test_spec_plan_by_form(monkeypatch, args, requested, want):
    """spec_plan: refused without drafts; the MTP form (draft_steps) exactly as before; the DFly2 form (dfly2, no
    draft_steps) granted up to the drafter's block - 1 drafts, with the same contract fields. The admission answer
    only: this class does not build the DFly2 form (next test), so nothing here is evidence of speculation on
    tencent/Hy4 (that is the loop over BoardEngine: the DFly2 board tests and the serving smoke run's /stats)."""
    pytest.importorskip(
        PLUGIN, exc_type=ImportError
    )  # (the finder first: it puts a checkout of the plugin on the path)
    spec = pytest.importorskip("vllm_tt_plugin.spec_decode")
    from models.experimental.hy4_preview.fused.mtp import plan as MP

    assert MP.MAX_WIDTH == 7
    # (the MTP form's grant needs the fork's scheduler, vllm_tt_plugin.hy4: present here; its absence is
    # test_draft_steps_rejected_without_hy4_fork's)
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error", lambda: None
    )
    monkeypatch.setenv(MODEL_ARGS_ENV, json.dumps(args))
    out = HYV4EngineForCausalLM.spec_plan(None, 8, requested)
    if want is None:
        assert isinstance(out, spec.SpecReject), out
        return
    assert isinstance(out, spec.SpecPlan) and out.effective_k == want, out
    assert (out.lanes_per_request, out.extra_bytes_per_seq, out.extra_bytes_per_token) == (1, 0, 0)
    assert out.accept_modes == ("fused_sample",) and out.drafter_state == "internal" and out.supports_narrow_decode


def test_the_dfly2_form_is_not_built_by_this_class(monkeypatch):
    """The DFly2 form is the serving loop's (BoardEngine); this class refuses it by name before anything is built."""
    monkeypatch.setenv(MODEL_ARGS_ENV, json.dumps({"dfly2": "bf16", "layers": 6}))
    monkeypatch.setenv("HY4_VLLM_POOL_FRAMES", "16")
    with pytest.raises(NotImplementedError, match="HY4_VLLM_CLASS=sched"):  # allow-pytest.raises: host, no device
        HYV4EngineForCausalLM.initialize_vllm_model(None, None, 8, 65536)


@pytest.mark.parametrize("prompt_len", [1, 5000, FRAME, FRAME + 1, 20000])
def test_decode_side_one_token_tail_prefill_bypasses_prefill_stack(prompt_len):
    """D-side disaggregated prefill arrives with start == end - 1 at arbitrary N - 1 after RDMA loaded [0, N - 1)."""
    m, blocks = make()
    rng = random.Random(100 + prompt_len)
    prompt = rand(rng, prompt_len)
    frames = frames_for(blocks, len(prompt))
    # Simulate P's RDMA transfer having populated [0, prompt_len - 1) in D's pool frames.
    for pos, tok in enumerate(prompt[:-1]):
        m.model.pool[frames[pos // FRAME]][pos % FRAME] = tok
    m.note_kv_blocks_loaded(frames)

    first = chunk(m, prompt, frames, slot=0, start=prompt_len - 1, end=prompt_len)
    out = generate(m, {0: (frames, prompt, first)}, 6)[0]
    assert out == expected(prompt, 6)
    assert m.count["prefill_passes"] == 0 and m.count["copy_in"] == 0 and m.count["copy_out"] == 0
    assert m.count["first_token_passes"] == 1


def test_note_kv_blocks_loaded_invalidates_workbench_after_failed_load_and_rdma_reuse():
    """Failed load -> local prefill caches frame f in _bench -> RDMA overwrites f -> later local prefill copies in f."""
    m, blocks = make()
    rng = random.Random(202)
    prompt_a = rand(rng, 9000)
    prompt_b = rand(rng, 12000)
    frames = frames_for(blocks, len(prompt_b))

    # 1. Local prefill of prompt A (e.g. after a failed load on D): caches frame frames[0] in _bench[0].
    prefill(m, prompt_a, frames, slot=0)
    assert m._bench[0] == (frames[0], m._version[frames[0]])

    # 2. vLLM frees frames[0] and RDMA loads prompt B's first 8,192 tokens directly into frames[0].
    for pos in range(FRAME):
        m.model.pool[frames[0]][pos] = prompt_b[pos]
    m.note_kv_blocks_loaded([frames[0]])

    # 3. A subsequent local prefill starting at FRAME must copy_in frames[0] instead of reading prompt A from _bench[0].
    copy_in_before = m.count["copy_in"]
    first_b = prefill(m, prompt_b, frames, slot=1, start=FRAME)
    assert m.count["copy_in"] == copy_in_before + 1
    out_b = generate(m, {1: (frames, prompt_b, first_b)}, 6)[1]
    assert out_b == expected(prompt_b, 6)


def test_allocate_kv_cache_and_get_kv_transfer_layout_with_frame_major_pool():
    """Option A: one logical layer carrying frame-major latent (78L) and index (21L) pool tensors across 32 chips."""
    from types import SimpleNamespace

    from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames

    class FakeTensor:
        def __init__(self, chips=32):
            self._chips = chips

        def device(self):
            return SimpleNamespace(get_num_devices=lambda: self._chips)

    pool_frames = 16
    lat_store = kv_frames.Store(kv_frames.LATENT, pool_frames, 1)
    idx_store = kv_frames.Store(kv_frames.INDEX, pool_frames, 1)
    lat_tensor, idx_tensor = FakeTensor(32), FakeTensor(32)
    model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=pool_frames)
    model.pool = [(lat_tensor, lat_store), (idx_tensor, idx_store)]
    engine = HYV4EngineForCausalLM(model, 8, WIDTH * FRAME, pool_frames)

    allocated = engine.allocate_kv_cache((pool_frames, 1, FRAME, 576), torch.bfloat16, 78)
    assert allocated == (lat_tensor, idx_tensor)

    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["model.hy4.kv_pool"])]
    )
    layout = engine.get_kv_transfer_layout(allocated, kv_cache_config)
    assert list(layout) == ["model.hy4.kv_pool"]
    (lat_part, idx_part) = layout["model.hy4.kv_pool"]
    assert lat_part == (lat_tensor, 14_057_472, tuple((i,) for i in range(32)))
    assert idx_part == (idx_tensor, 731_136, tuple((i,) for i in range(32)))

    # Slot-major index store (cap > 1) must be refused loudly.
    slot_major_idx = kv_frames.Store(kv_frames.INDEX, 2, 8)
    model.pool = [(lat_tensor, lat_store), (idx_tensor, slot_major_idx)]
    with pytest.raises(ValueError, match="frame-major index pool"):
        engine.get_kv_transfer_layout(allocated, kv_cache_config)


def test_get_kv_cache_spec_declares_single_mla_logical_layer():
    """Option A: one logical MLAAttentionSpec layer for the packed frame-major pool."""
    from types import SimpleNamespace

    vllm_kv = pytest.importorskip("vllm.v1.kv_cache_interface")
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=FRAME, cache_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, get_head_size=lambda: 576),
    )
    spec_map = HYV4EngineForCausalLM.get_kv_cache_spec(vllm_config)
    assert list(spec_map) == ["model.hy4.kv_pool"]
    spec = spec_map["model.hy4.kv_pool"]
    assert isinstance(spec, vllm_kv.MLAAttentionSpec)
    assert spec.block_size == FRAME and spec.num_kv_heads == 1 and spec.head_size == 576

    bad_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
        model_config=SimpleNamespace(dtype=torch.bfloat16, get_head_size=lambda: 576),
    )
    with pytest.raises(ValueError, match="8192"):
        HYV4EngineForCausalLM.get_kv_cache_spec(bad_config)


def test_default_initialize_enables_real_logits_and_keeps_auto_key_slots(monkeypatch):
    """initialize_vllm_model defaults keep_logits=True and leaves key_slots unset (PrefillDecodeModel 'auto')."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import MODEL_ENV, POOL_ENV

    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    monkeypatch.delenv("HY4_KEY_SLOTS", raising=False)
    monkeypatch.delenv(ONE_HOT_ENV, raising=False)
    monkeypatch.setenv(MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel.on_mesh")
    monkeypatch.setenv(POOL_ENV, "40")
    monkeypatch.setattr(
        HYV4EngineForCausalLM,
        "model_capabilities",
        dict(HYV4EngineForCausalLM.model_capabilities, greedy_tokens_only=False),
    )

    eng = HYV4EngineForCausalLM.initialize_vllm_model(
        hf_config=None, mesh_device=None, max_batch_size=8, max_seq_len=WIDTH * FRAME
    )
    assert eng.supports_logits is True
    assert "key_slots" not in eng.model.ignored
    # Host-sampled prefill returns real logits (10.0 vs 9.0 in ScriptedPoolModel), not synthetic +1e4/-1e4.
    prompt = rand(random.Random(303), 100)
    frames = [1]
    logits = eng.prefill_forward(
        tokens=torch.tensor([prompt], dtype=torch.int32),
        start_pos=np.array([0]),
        prompt_lens=np.array([len(prompt)]),
        page_table=page([frames]),
        empty_slots=[0],
        sampling_params=None,
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    top2 = torch.topk(torch.log_softmax(logits[0, 0], dim=-1), 2).values.tolist()
    assert top2[0] > -5.0 and top2[1] > -5.0 and abs((top2[0] - top2[1]) - 1.0) < 1e-4

    # Explicit keep_logits=False without vllm_tt_plugin.hy4 is refused even with HY4_VLLM_ONE_HOT=1.
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"keep_logits": false}')
    monkeypatch.setenv(ONE_HOT_ENV, "1")
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )
    with pytest.raises(ValueError, match="keep_logits=False"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            hf_config=None, mesh_device=None, max_batch_size=8, max_seq_len=WIDTH * FRAME
        )

    # Device-sampled logprobs=0 (enable_log_probs=[True]) returns (token_ids, sampled_logprobs) on prefill and decode.
    from types import SimpleNamespace

    sp = SimpleNamespace(enable_log_probs=[True])
    pf_out = eng.prefill_forward(
        tokens=torch.tensor([prompt], dtype=torch.int32),
        start_pos=np.array([0]),
        prompt_lens=np.array([len(prompt)]),
        page_table=page([frames]),
        empty_slots=[0],
        sampling_params=sp,
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    assert isinstance(pf_out, tuple) and len(pf_out) == 2
    pf_ids, pf_lp = pf_out
    assert int(pf_ids[0]) == expected(prompt, 1)[0]
    assert abs(float(pf_lp[0]) - top2[0]) < 1e-4

    B = 8
    dec_tokens = torch.zeros(B, 1, dtype=torch.int32)
    dec_pos = torch.full((B,), -1, dtype=torch.int32)
    dec_tokens[0, 0], dec_pos[0] = int(pf_ids[0]), len(prompt)
    dec_tables = [[] for _ in range(B)]
    dec_tables[0] = frames
    dec_out = eng.decode_forward(
        tokens=dec_tokens,
        start_pos=dec_pos,
        page_table=page(dec_tables),
        sampling_params=SimpleNamespace(enable_log_probs=[True] + [False] * (B - 1)),
    )
    assert isinstance(dec_out, tuple) and len(dec_out) == 2
    dec_ids, dec_lp = dec_out
    assert int(dec_ids[0]) == expected(prompt, 2)[1]
    assert abs(float(dec_lp[0]) - top2[0]) < 1e-4


def test_initialize_checks_draft_steps_before_build_and_closes_on_init_failure(monkeypatch):
    """draft_steps fails before factory runs; if __init__ raises after build, model.close() runs."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import MODEL_ENV, POOL_ENV

    built = []

    def tracking_factory(mesh_device, **kw):
        m = ScriptedPoolModel(mesh_device=mesh_device, **kw)
        built.append(m)
        return m

    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.scripted_pool.ScriptedPoolModel.on_mesh",
        staticmethod(tracking_factory),
    )
    monkeypatch.setenv(MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel.on_mesh")
    monkeypatch.setenv(POOL_ENV, "40")
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )

    # 1. draft_steps=0 fails BEFORE factory is called.
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"draft_steps": 0}')
    with pytest.raises(RuntimeError, match="vllm_tt_plugin.hy4"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            hf_config=None, mesh_device=None, max_batch_size=8, max_seq_len=WIDTH * FRAME
        )
    assert len(built) == 0

    # 2. If __init__ fails after factory constructs the model (e.g. max_batch_size > 8), close() runs.
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    with pytest.raises(AssertionError, match="max-num-seqs"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            hf_config=None, mesh_device=None, max_batch_size=16, max_seq_len=WIDTH * FRAME
        )
    assert len(built) == 1 and built[0].closed == 1


def test_get_prefill_chunk_alignment_tracks_configured_grid(monkeypatch):
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    monkeypatch.delenv("HY4_PREFILL_SHORT", raising=False)
    monkeypatch.delenv("HY4_PREFILL_LONG", raising=False)
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 4096
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"prefill_grid": 512}')
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 512
    # prefill_short with prefill_long=False or 0 (and via env vars).
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"prefill_long": false, "prefill_short": 1024}')
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 1024
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"prefill_long": 0, "prefill_short": "1024,2048"}')
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 2048
    # A model whose real prefill_grid does not divide the declared alignment fails at __init__.
    with pytest.raises(ValueError, match="2048.*4096"):
        make()
    monkeypatch.delenv(MODEL_ARGS_ENV, raising=False)
    monkeypatch.setenv("HY4_PREFILL_SHORT", "1024")
    monkeypatch.setenv("HY4_PREFILL_LONG", "0")
    assert HYV4EngineForCausalLM.get_prefill_chunk_alignment(None) == 1024


def test_draft_steps_rejected_without_hy4_fork(monkeypatch):
    """Draft builds fail loudly at spec_plan / __init__ when vllm_tt_plugin.hy4 is absent."""
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"draft_steps": 0}')
    with pytest.raises(RuntimeError, match="vllm_tt_plugin.hy4"):
        make(draft_steps=0)
    spec_mod = pytest.importorskip("vllm_tt_plugin.spec_decode")
    plan = HYV4EngineForCausalLM.spec_plan(None, max_num_seqs=8, requested_k=1)
    assert isinstance(plan, spec_mod.SpecReject) and "vllm_tt_plugin.hy4" in plan.reason


def test_note_kv_blocks_loaded_none_invalidates_workbench_conservatively():
    """Custom connectors passing None invalidate _bench so reused frames copy in fresh pool data."""
    m, blocks = make()
    rng = random.Random(404)
    prompt_a = rand(rng, 9000)
    prompt_b = rand(rng, 12000)
    frames = frames_for(blocks, len(prompt_b))

    prefill(m, prompt_a, frames, slot=0)
    assert 0 in m._bench

    for pos in range(FRAME):
        m.model.pool[frames[0]][pos] = prompt_b[pos]
    m.note_kv_blocks_loaded(None)
    assert m._bench == {}

    copy_in_before = m.count["copy_in"]
    first_b = prefill(m, prompt_b, frames, slot=1, start=FRAME)
    assert m.count["copy_in"] == copy_in_before + 1
    assert generate(m, {1: (frames, prompt_b, first_b)}, 6)[1] == expected(prompt_b, 6)


def test_topup_note_kv_blocks_loaded_invalidates_recorded_halves():
    """HYV4EngineTopUp must not copy a lower half that an external KV connector overwrote."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_topup import HYV4EngineTopUp

    model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40)
    m = HYV4EngineTopUp(model, 8, WIDTH * FRAME, 40)
    blocks = Blocks(40)
    rng = random.Random(505)
    prompt_a = rand(rng, 5000)
    prompt_b = rand(rng, 5000)
    frames = frames_for(blocks, len(prompt_a))

    # 1. Local prefill of prompt A records lower half of frames[0].
    prefill(m, prompt_a, frames, slot=0)
    assert m.count["halves_recorded"] == 1 and m.count["topups"] == 0

    # 2. External KV connector overwrites frames[0] with prompt B's tokens.
    for pos in range(len(prompt_b)):
        model.pool[frames[0]][pos] = prompt_b[pos]
    m.note_kv_blocks_loaded([frames[0]])

    # 3. Prompt C sharing prompt A's first 4,096 tokens must run the prefill stack, NOT top up from frames[0].
    prompt_c = prompt_a[:CHUNK] + rand(rng, 900)
    frames_c = blocks.take(1)
    passes_before = m.count["prefill_passes"]
    first_c = prefill(m, prompt_c, frames_c, slot=1)
    assert m.count["topups"] == 0 and m.count["prefill_passes"] > passes_before
    assert generate(m, {1: (frames_c, prompt_c, first_c)}, 6)[1] == expected(prompt_c, 6)

    # 4. Conservative None invalidation clears _halves completely.
    assert len(m._halves) > 0
    m.note_kv_blocks_loaded(None)
    assert len(m._halves) == 0


def test_prefill_only_materializes_full_prompt_and_supports_8192_to_8193_prefix_reuse():
    """M2 P-only materializes all [0, N) including N - 1 so P's prefix cache and NIXL frames are complete."""
    from types import SimpleNamespace

    p_model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40, role="prefill")
    d_model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40, keep_logits=True, role="decode")
    p_eng = HYV4EngineForCausalLM(p_model, 8, WIDTH * FRAME, 40)
    d_eng = HYV4EngineForCausalLM(d_model, 8, WIDTH * FRAME, 40)
    assert p_eng.role == "prefill" and p_eng.stats()["role"] == "prefill"
    assert d_eng.role == "decode" and d_eng.stats()["role"] == "decode"
    assert p_model.dm is None and d_model.bench is None

    rng = random.Random(2026)
    prompt_8192 = rand(rng, FRAME)
    p_blocks, d_blocks = Blocks(40), Blocks(40)
    f8192_p = p_blocks.take(1)

    # 1. Run 8,192-token prompt on P-only in two 4,096-token chunks.
    for start in range(0, FRAME, CHUNK):
        end = start + CHUNK
        is_final = end == FRAME
        p_eng.prefill_forward(
            torch.tensor([prompt_8192[:end]], dtype=torch.int64),
            start_pos=torch.tensor([start], dtype=torch.int64),
            prompt_lens=torch.tensor([end], dtype=torch.int64),
            page_table=page([f8192_p]),
            empty_slots=torch.tensor([0], dtype=torch.int64),
            next_token_ids=torch.tensor([-1 if is_final else prompt_8192[end]], dtype=torch.int64),
        )
    assert p_eng.count["first_token_passes"] == 0 and p_eng.count["decode_passes"] == 0
    # All 8,192 tokens including position 8,191 must be materialized in P's pool frame.
    assert (p_model.pool[f8192_p[0]][:FRAME] == prompt_8192).all()

    # 2. Run 8,193-token prompt sharing frame 0 on P-only (start=8192, end=8193).
    prompt_8193 = prompt_8192 + rand(rng, 1)
    f8193_p = f8192_p + p_blocks.take(1)
    p_eng.prefill_forward(
        torch.tensor([prompt_8193], dtype=torch.int64),
        start_pos=torch.tensor([FRAME], dtype=torch.int64),
        prompt_lens=torch.tensor([FRAME + 1], dtype=torch.int64),
        page_table=page([f8193_p]),
        empty_slots=torch.tensor([0], dtype=torch.int64),
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    assert int(p_model.pool[f8193_p[1]][0]) == prompt_8193[FRAME]

    # 3. Simulate RDMA transfer of P's frames -> D-only pool and verify bit-exact decode.
    f8193_d = d_blocks.take(2)
    for pf, df in zip(f8193_p, f8193_d):
        d_model.pool[df][:] = p_model.pool[pf]
    d_eng.note_kv_blocks_loaded(f8193_d)
    first = d_eng.prefill_forward(
        torch.tensor([prompt_8193], dtype=torch.int64),
        start_pos=torch.tensor([len(prompt_8193) - 1], dtype=torch.int64),
        prompt_lens=torch.tensor([len(prompt_8193)], dtype=torch.int64),
        page_table=page([f8193_d]),
        empty_slots=torch.tensor([0], dtype=torch.int64),
        sampling_params=SimpleNamespace(enable_log_probs=False),
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    got = generate(d_eng, {0: (f8193_d, prompt_8193, int(first[0]))}, 8)[0]
    assert got == expected(prompt_8193, 8)
    assert d_eng.count["prefill_passes"] == 0 and d_eng.count["copy_in"] == 0


def test_prefill_only_rejects_unaligned_start_and_decode_forward():
    """P-only enforces grid-aligned prefill starts, returns dummy output/logits, and refuses decode_forward."""
    from types import SimpleNamespace

    p_model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40, role="prefill")
    p_eng = HYV4EngineForCausalLM(p_model, 8, WIDTH * FRAME, 40)
    rng = random.Random(2027)
    prompt = rand(rng, FRAME)
    frames = [1]
    # Aligned final chunk with logprobs returns placeholder token/logprob tensors without invoking DecodeModel.
    p_eng.prefill_forward(
        torch.tensor([prompt[:CHUNK]], dtype=torch.int64),
        start_pos=torch.tensor([0], dtype=torch.int64),
        prompt_lens=torch.tensor([CHUNK], dtype=torch.int64),
        page_table=page([frames]),
        empty_slots=torch.tensor([0], dtype=torch.int64),
        next_token_ids=torch.tensor([prompt[CHUNK]], dtype=torch.int64),
    )
    out_ids, out_lp = p_eng.prefill_forward(
        torch.tensor([prompt], dtype=torch.int64),
        start_pos=torch.tensor([CHUNK], dtype=torch.int64),
        prompt_lens=torch.tensor([FRAME], dtype=torch.int64),
        page_table=page([frames]),
        empty_slots=torch.tensor([0], dtype=torch.int64),
        sampling_params=SimpleNamespace(enable_log_probs=True),
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    assert out_ids.shape == (1,) and out_lp.shape == (1,)
    # Host-sampled aligned call also returns finite dummy logits without invoking DecodeModel.
    out_logits = p_eng.prefill_forward(
        torch.tensor([prompt], dtype=torch.int64),
        start_pos=torch.tensor([CHUNK], dtype=torch.int64),
        prompt_lens=torch.tensor([FRAME], dtype=torch.int64),
        page_table=page([frames]),
        empty_slots=torch.tensor([0], dtype=torch.int64),
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    assert out_logits.shape == (1, 1, p_eng._vocab())
    # Unaligned start_pos is rejected (no silent skip on P-only).
    with pytest.raises(AssertionError, match="multiples of"):
        p_eng.prefill_forward(
            torch.tensor([prompt], dtype=torch.int64),
            start_pos=torch.tensor([FRAME - 1], dtype=torch.int64),
            prompt_lens=torch.tensor([FRAME], dtype=torch.int64),
            page_table=page([frames]),
            empty_slots=torch.tensor([0], dtype=torch.int64),
            next_token_ids=torch.tensor([-1], dtype=torch.int64),
        )
    with pytest.raises(RuntimeError, match="role='prefill'"):
        p_eng.decode_forward(
            torch.tensor([[prompt[-1]]], dtype=torch.int64),
            start_pos=torch.tensor([FRAME], dtype=torch.int64),
            page_table=page([frames]),
            sampling_params=SimpleNamespace(enable_log_probs=False),
        )


@pytest.mark.parametrize("prompt_len", [1, 4097, 5000, FRAME, FRAME + 1, 20000])
def test_decode_only_1p1d_parity_and_prefill_refusal(prompt_len):
    """P-only -> simulated RDMA -> D-only matches expected() across aligned/unaligned lengths; D refuses full prefill."""
    from types import SimpleNamespace

    p_model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40, role="prefill")
    d_model = ScriptedPoolModel(max_positions=WIDTH * FRAME, pool_frames=40, keep_logits=True, role="decode")
    p_eng = HYV4EngineForCausalLM(p_model, 8, WIDTH * FRAME, 40)
    d_eng = HYV4EngineForCausalLM(d_model, 8, WIDTH * FRAME, 40)

    rng = random.Random(3000 + prompt_len)
    prompt = rand(rng, prompt_len)
    n_frames = -(-prompt_len // FRAME)
    n_decode_frames = -(-(prompt_len + 6) // FRAME)
    p_frames = list(range(1, 1 + n_frames))
    d_frames = list(range(10, 10 + n_decode_frames))

    # P-only prefills in CHUNK-sized steps.
    for start in range(0, prompt_len, CHUNK):
        end = min(start + CHUNK, prompt_len)
        is_final = end == prompt_len
        p_eng.prefill_forward(
            torch.tensor([prompt[:end]], dtype=torch.int64),
            start_pos=torch.tensor([start], dtype=torch.int64),
            prompt_lens=torch.tensor([end], dtype=torch.int64),
            page_table=page([p_frames]),
            empty_slots=torch.tensor([0], dtype=torch.int64),
            next_token_ids=torch.tensor([-1 if is_final else prompt[end]], dtype=torch.int64),
        )
    # Simulated direct-DRAM RDMA transfer P -> D (prompt frames only; trailing decode frame starts fresh on D).
    for pf, df in zip(p_frames, d_frames[:n_frames]):
        d_model.pool[df][:] = p_model.pool[pf]
    d_eng.note_kv_blocks_loaded(d_frames[:n_frames])

    # D-only runs 1-token tail and 6 decode steps.
    first = d_eng.prefill_forward(
        torch.tensor([prompt], dtype=torch.int64),
        start_pos=torch.tensor([prompt_len - 1], dtype=torch.int64),
        prompt_lens=torch.tensor([prompt_len], dtype=torch.int64),
        page_table=page([d_frames]),
        empty_slots=torch.tensor([0], dtype=torch.int64),
        sampling_params=SimpleNamespace(enable_log_probs=False),
        next_token_ids=torch.tensor([-1], dtype=torch.int64),
    )
    assert generate(d_eng, {0: (d_frames, prompt, int(first[0]))}, 6)[0] == expected(prompt, 6)
    assert d_eng.count["prefill_passes"] == 0 and d_eng.count["copy_in"] == 0 and d_eng.count["copy_out"] == 0

    # D-only refuses any non-tail prefill (direct-to-D unrouted prompt or unhandled preemption).
    if prompt_len > 1:
        with pytest.raises(RuntimeError, match="role='decode'"):
            d_eng.prefill_forward(
                torch.tensor([prompt[: min(prompt_len, CHUNK)]], dtype=torch.int64),
                start_pos=torch.tensor([0], dtype=torch.int64),
                prompt_lens=torch.tensor([min(prompt_len, CHUNK)], dtype=torch.int64),
                page_table=page([d_frames]),
                empty_slots=torch.tensor([0], dtype=torch.int64),
                next_token_ids=torch.tensor([-1], dtype=torch.int64),
            )


def test_initialize_vllm_model_maps_kv_role_to_role_and_key_slots(monkeypatch):
    """initialize_vllm_model maps kv_role to role='prefill'/'decode'/'both' and defaults key_slots='frame'."""
    from models.experimental.hy4_preview.fused.serve.generator_vllm_engine import MODEL_ENV, POOL_ENV

    seen: list[dict] = []

    def tracking_factory(mesh_device, **kwargs):
        seen.append(dict(kwargs))
        return ScriptedPoolModel(mesh_device=mesh_device, **kwargs)

    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.scripted_pool.ScriptedPoolModel.on_mesh",
        staticmethod(tracking_factory),
    )
    monkeypatch.setenv(MODEL_ENV, "models.experimental.hy4_preview.fused.serve.scripted_pool:ScriptedPoolModel.on_mesh")
    monkeypatch.setenv(POOL_ENV, "40")
    monkeypatch.setattr(
        "models.experimental.hy4_preview.fused.serve.generator_vllm_engine._hy4_fork_import_error",
        lambda: "missing vllm_tt_plugin.hy4",
    )

    # 1. kv_producer -> role='prefill', key_slots='frame'; keep_logits=False allowed (no decode model on P).
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"keep_logits": false}')
    p_eng = HYV4EngineForCausalLM.initialize_vllm_model(
        None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role="kv_producer"
    )
    assert p_eng.role == "prefill" and seen[-1]["role"] == "prefill" and seen[-1]["key_slots"] == "frame"

    # 2. kv_consumer -> role='decode', key_slots='frame' (with full-capacity pool_frames >= 8*8+1=65).
    monkeypatch.setenv(POOL_ENV, "65")
    monkeypatch.setenv(MODEL_ARGS_ENV, "{}")
    d_eng = HYV4EngineForCausalLM.initialize_vllm_model(
        None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role="kv_consumer"
    )
    assert d_eng.role == "decode" and seen[-1]["role"] == "decode" and seen[-1]["key_slots"] == "frame"

    # 2b. TEMPORARY Option A guard: kv_consumer refuses undersized pool_frames (< 8*8+1=65).
    monkeypatch.setenv(POOL_ENV, "64")
    with pytest.raises(ValueError, match="full-capacity 65"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role="kv_consumer"
        )
    monkeypatch.setenv(POOL_ENV, "40")

    # 3. kv_role=None / 'kv_both' -> role='both'.
    both_eng = HYV4EngineForCausalLM.initialize_vllm_model(
        None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role="kv_both"
    )
    assert both_eng.role == "both" and seen[-1]["role"] == "both"

    # 4. Conflicting HY4_VLLM_MODEL_ARGS["role"] with kv_producer / kv_consumer raises ValueError.
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"role": "both"}')
    for conflicting_kv_role in ("kv_producer", "kv_consumer"):
        with pytest.raises(ValueError, match="conflicts with kv_role"):
            HYV4EngineForCausalLM.initialize_vllm_model(
                None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role=conflicting_kv_role
            )
    # Matching explicit role is accepted, and explicit role works with kv_role=None.
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"role": "prefill"}')
    matched_eng = HYV4EngineForCausalLM.initialize_vllm_model(
        None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role="kv_producer"
    )
    assert matched_eng.role == "prefill" and seen[-1]["role"] == "prefill"
    monkeypatch.setenv(MODEL_ARGS_ENV, '{"role": "both"}')
    explicit_eng = HYV4EngineForCausalLM.initialize_vllm_model(
        None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role=None
    )
    assert explicit_eng.role == "both" and seen[-1]["role"] == "both"

    # 5. Unsupported kv_role raises ValueError.
    monkeypatch.setenv(MODEL_ARGS_ENV, "{}")
    with pytest.raises(ValueError, match="unsupported kv_role"):
        HYV4EngineForCausalLM.initialize_vllm_model(
            None, None, max_batch_size=8, max_seq_len=WIDTH * FRAME, kv_role="invalid_role"
        )

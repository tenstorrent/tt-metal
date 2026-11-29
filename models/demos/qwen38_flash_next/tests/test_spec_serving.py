# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding as a server drives it (tt/spec_serving.py SpecSteps, the vLLM wrapper's spec_decode_forward),
on the host: no device.

The stand-in device and verifier are test_spec_joins' (each slot's context on the host; the target's greedy token
depends on the last two tokens). A "server" here does what vLLM does with speculative tokens: it keeps each request's
tokens, schedules the drafts the last step returned (sometimes fewer: its token budget), appends the emitted tokens,
ends a request at its max tokens and gives its slot to the next request in the queue. Every request's tokens must
equal plain greedy decoding, whatever the drafts, joins, slot reuse or step widths.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tests.test_spec_joins import (
    COLS,
    ROWS,
    VOCAB,
    _Device,
    _greedy,
    _prompts,
    _Verifier,
)
from models.demos.qwen38_flash_next.tt.spec_policy import KByLive
from models.demos.qwen38_flash_next.tt.spec_serving import SpecSteps


class _Model(SimpleNamespace):
    """The model calls SpecSteps makes, on _Device; settle_gdn_slots counts its calls; slots.position as vLLM computes
    it (a slot's context length: the prompt and the inputs it kept, so its next input sits there)."""

    def __init__(self, device):
        super().__init__(
            rows=ROWS,
            cols=COLS,
            vocab=VOCAB,
            mtp_first_draft=device.mtp_first_draft,
            context_room=device.context_room,
            settles=0,
        )
        self.device = device
        self.slots = SimpleNamespace(position=_Positions(device))
        self.device_sampler = None

    def settle_gdn_slots(self):
        self.settles += 1


class _Positions:
    def __init__(self, device):
        self.device = device

    def __getitem__(self, rc):
        r, c = rc
        return len(self.device.ctx.get(r * COLS + c, []))


def _steps(widths=(3,), policy=None, wrong_chain=False, max_seq_len=1 << 20):
    device = _Device(wrong_chain, max_seq_len)
    model = _Model(device)
    steps = SpecSteps(model, {w: _Verifier(device, w) for w in widths}, policy)
    return steps, device, model


def _serve(steps, device, queue, max_tokens, n_slots=ROWS * COLS, cut=None, seed=0):
    """A vLLM-like loop over SpecSteps: requests from queue take free slots (prefill, first token, join), each step
    verifies every running request with the drafts of its last step (cut: a function that may shorten them, as a
    token budget does), a request ends at max_tokens. -> {request index: its tokens}."""
    gen = torch.Generator().manual_seed(seed)
    pending = list(enumerate(queue))
    running = {}  # slot -> [request index, tokens, drafts]
    done = {}
    while pending or running:
        joins = {}
        for slot in range(n_slots):
            if slot in running or not pending:
                continue
            i, prompt = pending.pop(0)
            first = int(device.prefill_slots({slot: prompt})[slot].argmax())
            running[slot] = [i, [first], []]
            joins[slot] = first
        for slot, drafts in steps.join(joins).items():
            running[slot][2] = drafts
        for slot in [s for s, (_, toks, _) in running.items() if len(toks) >= max_tokens]:
            i, toks, _ = running.pop(slot)
            done[i] = toks[:max_tokens]
        if not running:
            continue
        inputs = {}
        for slot, (_, toks, drafts) in running.items():
            if cut is not None:
                drafts = cut(drafts, gen)
            inputs[slot] = (toks[-1], drafts)
        result = steps.step(inputs)
        for slot, (emitted, drafts) in result.items():
            assert 1 <= len(emitted) <= len(inputs[slot][1]) + 1
            running[slot][1].extend(emitted)
            running[slot][2] = drafts
    return done


@pytest.mark.parametrize("wrong_chain", [False, True])
@pytest.mark.parametrize("k", [1, 3])
def test_served_requests_equal_plain_greedy_with_slot_reuse(k, wrong_chain):
    steps, device, model = _steps((k,), wrong_chain=wrong_chain)
    queue = _prompts(range(3, 3 + 2 * ROWS * COLS + 3))  # more requests than slots: finished slots take new ones
    out = _serve(steps, device, queue, max_tokens=12)
    assert sorted(out) == list(range(len(queue)))
    for i, prompt in enumerate(queue):
        assert out[i] == _greedy(prompt.tolist(), 12), f"request {i}"
    assert model.settles >= 1  # joins after verify steps settle first
    if not wrong_chain and k > 1:
        assert steps.acceptance_by_depth()[0] == 1.0  # right drafts are all accepted


def test_drafts_the_server_cuts_still_give_greedy_tokens():
    steps, device, _ = _steps((3,))
    queue = _prompts(range(10, 10 + ROWS * COLS))

    def cut(drafts, gen):
        return drafts[: int(torch.randint(0, len(drafts) + 1, (1,), generator=gen))]

    out = _serve(steps, device, queue, max_tokens=15, cut=cut)
    for i, prompt in enumerate(queue):
        assert out[i] == _greedy(prompt.tolist(), 15)


def test_a_step_width_policy_switches_widths_and_keeps_greedy_tokens():
    policy = KByLive("1-3:3,4-8:2")
    steps, device, _ = _steps((2, 3), policy=policy)
    queue = _prompts(range(20, 20 + ROWS * COLS + 2))
    out = _serve(steps, device, queue, max_tokens=14)
    for i, prompt in enumerate(queue):
        assert out[i] == _greedy(prompt.tolist(), 14)
    assert set(policy.chosen) == {2, 3}  # a full batch steps at 2, the tail of the queue at 3


def test_policy_widths_need_verifiers_and_mtp_widths_of_at_least_two(expect_error):
    with expect_error(AssertionError, "have no verifier"):
        _steps((2,), policy=KByLive("1-8:3"))
    with expect_error(AssertionError, "widths >= 2"):
        _steps((1, 2), policy=KByLive("1-4:1,5-8:2"))


def test_slots_at_the_end_of_their_context_take_fewer_drafts_and_end_there():
    prompt = _prompts([7])[0]
    max_seq_len = len(prompt) + 6
    steps, device, _ = _steps((3,), max_seq_len=max_seq_len)
    first = int(device.prefill_slots({0: prompt})[0].argmax())
    toks, drafts = [first], steps.join({0: first})[0]
    while True:
        assert len(device.ctx[0]) + len(drafts) < max_seq_len, "a draft past max_seq_len"
        ((emitted, drafts),) = steps.step({0: (toks[-1], drafts)}).values()
        toks += emitted
        if device.context_room()[0, 0] < 0:
            assert drafts == []
            break
    assert toks == _greedy(prompt.tolist(), len(toks))


def test_settle_runs_once_after_verify_steps():
    steps, device, model = _steps((2,))
    prompt = _prompts([5])[0]
    first = int(device.prefill_slots({0: prompt})[0].argmax())
    steps.settle()
    assert model.settles == 0  # no verify step yet
    drafts = steps.join({0: first})[0]
    steps.step({0: (first, drafts)})
    steps.settle()
    steps.settle()
    assert model.settles == 1


# ------------------------------------------------------------------------------------------- the vLLM wrapper's step


def _wrapper(monkeypatch, k=3, policy=""):
    from models.demos.qwen38_flash_next.tt import qwen38_vllm

    device = _Device()
    model = _Model(device)
    from models.demos.qwen38_flash_next.tt.run_config import RunConfig

    model.args = SimpleNamespace(run_config=RunConfig(spec_policy=policy))  # every other switch at its default
    monkeypatch.setattr(qwen38_vllm, "OnePassVerifier", lambda m, w: _Verifier(device, w))
    wrapper = qwen38_vllm.Qwen38FlashNextForCausalLM(model, per_lane=COLS, spec_tokens=k)
    monkeypatch.setattr(wrapper, "_note_decode_mode", lambda enable_trace: None)  # its config line needs a real model
    return wrapper, device, model


def _params(n, temperature=0.0, sampled=()):
    t = [temperature if s in sampled else 0.0 for s in range(n)]
    return SimpleNamespace(temperature=t, top_k=[20] * n, top_p=[0.95] * n)


def test_wrapper_steps_follow_vllms_spec_token_accounting(monkeypatch):
    """vLLM's view: a request at num_tokens with drafts d schedules 1 + d tokens at position num_tokens - 1; after the
    step num_computed_tokens = start + 1 + d - rejected, i.e. the next start_pos = num_tokens - 1 again. The wrapper's
    position check holds every step and the tokens are greedy."""
    wrapper, device, model = _wrapper(monkeypatch, k=3)
    n = ROWS * COLS
    prompts = _prompts(range(30, 30 + n))
    toks = {}
    for slot, prompt in enumerate(prompts):  # the prefill step of each request (its first token sampled greedily)
        cs = wrapper._chip_slot(slot)
        toks[slot] = [int(device.prefill_slots({cs: prompt})[cs].argmax())]
    drafts = {slot: [] for slot in range(n)}
    for _ in range(8):
        start = torch.tensor([len(prompts[s]) + len(toks[s]) - 1 for s in range(n)])
        tokens = torch.tensor([toks[s][-1] for s in range(n)])
        emitted, nxt = wrapper.spec_decode_forward(
            tokens, start, [drafts[s] for s in range(n)], sampling_params=_params(n), enable_trace=False
        )
        assert wrapper.take_spec_drafts() == {s: nxt[s] for s in range(n)}
        for s in range(n):
            toks[s] += emitted[s]
            drafts[s] = nxt[s]
    for s, prompt in enumerate(prompts):
        assert toks[s] == _greedy(prompt.tolist(), len(toks[s]))
        assert len(toks[s]) > 9, "drafts were accepted"  # 8 steps, the first without drafts (the join)


def test_wrapper_empty_slots_and_a_position_mismatch(monkeypatch, expect_error):
    wrapper, device, _ = _wrapper(monkeypatch, k=2)
    n = ROWS * COLS
    prompt = _prompts([3])[0]
    first = int(device.prefill_slots({0: prompt})[0].argmax())
    start = torch.full((n,), -1)
    start[0] = len(prompt)
    tokens = torch.zeros(n, dtype=torch.long)
    tokens[0] = first
    emitted, drafts = wrapper.spec_decode_forward(tokens, start, None, sampling_params=_params(n))
    assert emitted[0] == _greedy(prompt.tolist(), 2)[1:2] and all(e == [] for e in emitted[1:])
    assert len(drafts[0]) == 2 and all(d == [] for d in drafts[1:])
    start[0] = 0
    with expect_error(RuntimeError, "the model at"):
        wrapper.spec_decode_forward(tokens, start, drafts, sampling_params=_params(n))


def test_wrapper_steps_with_a_sampled_request_decode_plainly(monkeypatch):
    wrapper, device, model = _wrapper(monkeypatch, k=2)
    n = ROWS * COLS
    prompt = _prompts([4])[0]
    first = int(device.prefill_slots({0: prompt})[0].argmax())
    device.prefill_slots({1: prompt})
    start = torch.full((n,), -1)
    start[:2] = len(prompt)
    tokens = torch.zeros(n, dtype=torch.long)
    tokens[:2] = first
    emitted, _ = wrapper.spec_decode_forward(tokens, start, None, sampling_params=_params(n))  # greedy: a verify step
    calls = []

    def plain(tokens, start_pos, page_table=None, kv_cache=None, sampling_params=None, **kwargs):
        wrapper._settle_spec()
        calls.append(sampling_params)
        return torch.tensor([7] * n, dtype=torch.int32)

    monkeypatch.setattr(wrapper, "decode_forward", plain)
    start[:2] += torch.tensor([len(emitted[0]), len(emitted[1])])
    out, drafts = wrapper.spec_decode_forward(tokens, start, None, sampling_params=_params(n, 1.0, sampled={1}))
    assert len(calls) == 1 and out[:2] == [[7], [7]] and all(o == [] for o in out[2:])
    assert all(d == [] for d in drafts) and wrapper.take_spec_drafts() == {}
    assert model.settles == 1  # the plain step settled the verify step's GDN states first


def test_spec_widths_of_k_and_the_policy(expect_error):
    from models.demos.qwen38_flash_next.tt.qwen38_vllm import spec_widths

    assert spec_widths(0, "cost") == ((), "")
    assert spec_widths(3, "") == ((3,), "")
    assert spec_widths(3, "cost") == ((2, 3), "cost")
    assert spec_widths(2, "cost") == ((2,), "")
    assert spec_widths(3, "1-8:3,9-32:2") == ((2, 3), "1-8:3,9-32:2")
    with expect_error(ValueError, "beyond num_speculative_tokens"):
        spec_widths(2, "1-8:3,9-32:2")


def test_spec_policy_switch(expect_error):
    from models.demos.qwen38_flash_next.tt.run_config import SPEC_POLICY_ENV, RunConfig

    assert RunConfig.from_env(environ={}).spec_policy == ""
    assert RunConfig.from_env(environ={SPEC_POLICY_ENV: "none"}).spec_policy == ""
    assert RunConfig.from_env(environ={SPEC_POLICY_ENV: "cost"}).spec_policy == "cost"
    assert RunConfig.from_env(environ={SPEC_POLICY_ENV: "1-8:3,9-32:2"}).spec_policy == "1-8:3,9-32:2"
    with expect_error(ValueError, "widths >= 2"):
        RunConfig.from_env(environ={SPEC_POLICY_ENV: "1-8:3,9-32:1"})
    with expect_error(ValueError, "'cost' or a spec"):
        RunConfig.from_env(environ={SPEC_POLICY_ENV: "fast"})


def test_wrapper_row_split_requests_skip_the_mtp_join(monkeypatch):
    """A whole row split runs no MTP prompt pass (no last prompt residual): its first step must not call
    mtp_first_draft; it runs as a 0-draft row and its tokens stay greedy."""
    wrapper, device, model = _wrapper(monkeypatch, k=2)
    n = ROWS * COLS
    prompt = _prompts([6])[0]
    first = int(device.prefill_slots({0: prompt})[0].argmax())
    wrapper._spec_no_prompt_pass.add(0)  # as prefill_forward marks a whole row split
    joined = []
    monkeypatch.setattr(device, "mtp_first_draft", lambda tokens, active: joined.append(1))
    start = torch.full((n,), -1)
    start[0] = len(prompt)
    tokens = torch.zeros(n, dtype=torch.long)
    tokens[0] = first
    toks, drafts = [first], None
    for _ in range(4):
        emitted, nxt = wrapper.spec_decode_forward(tokens, start, drafts, sampling_params=_params(n))
        toks += emitted[0]
        start[0] += len(emitted[0])
        tokens[0] = toks[-1]
        drafts = nxt
    assert joined == []
    assert toks == _greedy(prompt.tolist(), len(toks))

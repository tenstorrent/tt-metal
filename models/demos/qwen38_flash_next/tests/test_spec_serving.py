# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding as a server drives it (tt/spec_serving.py SpecSteps, the vLLM wrapper's spec_decode_forward),
on the host: no device.

The stand-in device and verifier are test_spec_joins' (each slot's context on the host; the target's greedy token
depends on the last two tokens). A "server" here does what vLLM does with speculative tokens: it keeps each request's
tokens, schedules the drafts the last step returned (sometimes fewer: its token budget), appends the emitted tokens,
ends a request at its max tokens and gives its slot to the next request in the queue. Every request's tokens must
equal plain greedy decoding, whatever the drafts, joins, slot reuse or step widths.

Sampled requests (Task 146) on a bigram stand-in target (_BigramVerifier: the next token's logits = a fixed row per
previous token, split over 4 "chips" with each chip's top candidates, test_spec_sampled_verify's ToyOutputs): they go
through the verify step with the sampled targets (not a plain step), share it with greedy requests, a seeded request
emits exactly plain sampled decode's tokens (one draw per emitted token from its vLLM slot's generator), and only what
the sampled verify does not serve (logprobs, penalties, top-k off or beyond the candidates) decodes plainly.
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
from models.demos.qwen38_flash_next.tests.test_spec_sampled_verify import ToyOutputs, _plain_run
from models.demos.qwen38_flash_next.tt.sampling import SlotRequest, TokenSampler, UserParams
from models.demos.qwen38_flash_next.tt.spec_policy import KByLive
from models.demos.qwen38_flash_next.tt.spec_sampling import VerifySampling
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


def _wrapper(monkeypatch, k=3, policy="", make_verifier=_Verifier):
    from models.demos.qwen38_flash_next.tt import qwen38_vllm

    device = _Device()
    model = _Model(device)
    from models.demos.qwen38_flash_next.tt.run_config import RunConfig

    model.args = SimpleNamespace(run_config=RunConfig(spec_policy=policy))  # every other switch at its default
    monkeypatch.setattr(qwen38_vllm, "OnePassVerifier", lambda m, w: make_verifier(device, w))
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


@pytest.mark.parametrize(
    "plain_params, reason",
    [
        (UserParams(temperature=1.0, top_k=5, logprobs=True), "logprobs"),
        (UserParams(repetition_penalty=1.2), "penalties"),  # greedy too: the penalised argmax
        (UserParams(temperature=1.0, top_k=5, presence_penalty=0.5), "penalties"),
        (UserParams(temperature=1.0, top_k=0), "top-k off or beyond the candidates"),
        (UserParams(temperature=1.0, top_k=64), "top-k off or beyond the candidates"),
    ],
)
def test_wrapper_steps_the_sampled_verify_does_not_serve_decode_plainly(monkeypatch, plain_params, reason):
    """The explicit fallback (qwen38_vllm.spec_plain_step_reason): a batch with a request the sampled verify does not
    serve takes one plain decode step (decode_forward), every slot one token and no drafts, after settling the verify
    steps' GDN states; the next batch without it is a verify step again."""
    from models.demos.qwen38_flash_next.tt.qwen38_vllm import spec_plain_step_reason

    assert spec_plain_step_reason([UserParams(), plain_params], TokenSampler(VOCAB)) == reason
    wrapper, device, model = _wrapper(monkeypatch, k=2, make_verifier=_bigram_verifier)
    n = ROWS * COLS
    prompt = _prompts([4])[0]
    first = int(device.prefill_slots({0: prompt})[0].argmax())
    device.prefill_slots({1: prompt})
    start = torch.full((n,), -1)
    start[:2] = len(prompt)
    tokens = torch.zeros(n, dtype=torch.long)
    tokens[:2] = first
    sampled = UserParams(temperature=1.0, top_k=5)
    emitted, _ = wrapper.spec_decode_forward(tokens, start, None, sampling_params=_vllm_params([UserParams(), sampled]))
    calls = []

    def plain(tokens, start_pos, page_table=None, kv_cache=None, sampling_params=None, **kwargs):
        wrapper._settle_spec()
        calls.append(sampling_params)
        return torch.tensor([7] * n, dtype=torch.int32)

    monkeypatch.setattr(wrapper, "decode_forward", plain)
    start[:2] += torch.tensor([len(emitted[0]), len(emitted[1])])
    out, drafts = wrapper.spec_decode_forward(
        tokens, start, None, sampling_params=_vllm_params([UserParams(), plain_params])
    )
    assert len(calls) == 1 and out[:2] == [[7], [7]] and all(o == [] for o in out[2:])
    assert all(d == [] for d in drafts) and wrapper.take_spec_drafts() == {}
    assert model.settles == 1  # the plain step settled the verify step's GDN states first
    assert wrapper._spec_plain_reason == reason


# ------------------------------------------------------------------------------- sampled requests (Task 146)

BIGRAM_VOCAB = 104  # >= the stand-in's token ids (VOCAB), a multiple of the 4 chips' vocab parts
SAMPLED = UserParams(temperature=0.8, top_k=5, top_p=0.9)  # top_k within each chip's candidates (ToyOutputs: 8)


def _bigram_table():
    return torch.randn(BIGRAM_VOCAB, BIGRAM_VOCAB, generator=torch.Generator().manual_seed(77)) * 3.0


class _BigramVerifier(_Verifier):
    """_Verifier on a bigram target (the next token's logits = table[last token]) with sampled steps, as the traced
    SlotVerifyTrace(sampled=True) / OnePassVerifier: verify(..., sampling=) returns the sampled targets
    (VerifySampling.targets on the step's ToyOutputs) in place of the greedy picks. The MTP drafts guess the greedy
    next token after each target, the chain the greedy chain. calls: per step, "sampled" or "greedy" (and its kwargs).
    """

    def __init__(self, device, k, table=None):
        super().__init__(device, k)
        self.table = _bigram_table() if table is None else table
        self.calls = []

    def verify(self, tokens, active, **kwargs):
        sampling = kwargs.get("sampling")
        self.calls.append(("sampled" if sampling is not None else "greedy", sorted(kwargs)))
        outputs = ToyOutputs(self.table, tokens)
        picks = outputs.picks() if sampling is None else sampling.targets(outputs, tokens, active)
        taken = {}
        for r, c in active.any(dim=-1).nonzero().tolist():
            taken[r * COLS + c] = int(active[r, c].sum())
        self.drafts = self.table[picks].argmax(dim=-1)
        self.taken.append(taken)
        self._pending = (tokens.clone(), taken, picks)
        return picks

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        depth = self.k if depth is None else depth
        out = torch.zeros(ROWS, COLS, depth, dtype=torch.long)
        out[..., 0] = torch.as_tensor(first)
        for d in range(1, depth):
            out[..., d] = self.table[out[..., d - 1]].argmax(dim=-1)
        return out * torch.as_tensor(active, dtype=torch.long)[..., None]


def _bigram_verifier(device, k):
    return _BigramVerifier(device, k)


def _vllm_params(per_slot, n=ROWS * COLS):
    """vllm-tt-plugin TTSamplingParams-like lists of [UserParams] (the slots past them greedy)."""
    rows = list(per_slot) + [UserParams()] * (n - len(per_slot))
    fields = ("temperature", "top_k", "top_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed")
    out = SimpleNamespace(**{f: [getattr(p, f) for p in rows] for f in fields})
    out.enable_log_probs = [p.logprobs for p in rows]
    return out


def _bigram_greedy(table, first, n):
    out, last = [], first
    for _ in range(n):
        last = int(table[last].argmax())
        out.append(last)
    return out


def test_spec_steps_pass_sampling_only_for_a_step_with_a_sampled_slot():
    """SpecSteps.step: an all-greedy step calls verify exactly as before (no sampling argument); a step with a sampled
    slot passes its VerifySampling; greedy and sampled slots share the step and both get drafts."""
    device = _Device()
    model = _Model(device)
    verifier = _BigramVerifier(device, 2)
    steps = SpecSteps(model, {2: verifier})
    prompts = _prompts([3, 9])
    firsts = {s: int(device.prefill_slots({s: p})[s].argmax()) for s, p in enumerate(prompts)}
    drafts = steps.join(firsts)
    inputs = {s: (firsts[s], drafts[s]) for s in firsts}
    greedy = VerifySampling({(0, s): SlotRequest(s, UserParams()) for s in firsts}, TokenSampler(BIGRAM_VOCAB, 0))
    result = steps.step(inputs, sampling=greedy if greedy.active else None)
    assert verifier.calls[-1] == ("greedy", []) and steps.sampled_steps == 0
    inputs = {s: (out[-1], nxt) for s, (out, nxt) in result.items()}
    mixed = VerifySampling(
        {(0, 0): SlotRequest(0, UserParams()), (0, 1): SlotRequest(1, SAMPLED)}, TokenSampler(BIGRAM_VOCAB, 0)
    )
    result = steps.step(inputs, sampling=mixed)
    assert verifier.calls[-1] == ("sampled", ["sampling"]) and steps.sampled_steps == 1
    assert all(len(nxt) == 2 for _, nxt in result.values())


@pytest.mark.parametrize("k", [1, 3])
def test_wrapper_seeded_sampled_requests_take_the_verify_step_and_emit_plain_sampling_tokens(monkeypatch, k):
    """Two seeded sampled requests and a greedy one in one batch, through spec_decode_forward: every step is a verify
    step (decode_forward never runs), the sampled steps pass the requests' params, and each seeded request's tokens
    are exactly plain sampled decode's (its first token drawn from the prefill logits, then one candidate draw per
    token from its vLLM slot's generator), the greedy request's the greedy chain; drafts were accepted."""
    wrapper, device, model = _wrapper(monkeypatch, k=k, make_verifier=_bigram_verifier)
    monkeypatch.setattr(wrapper, "decode_forward", lambda *a, **kw: pytest.fail("a plain step ran"))
    n = ROWS * COLS
    params = [UserParams(temperature=0.8, top_k=5, top_p=0.9, seed=100 + i) for i in range(2)] + [UserParams()]
    users = len(params)
    prompts = _prompts(range(40, 40 + users))
    table = _bigram_table()
    toks = {}
    for slot, prompt in enumerate(prompts):  # prefill: the first token drawn as prefill_forward draws it
        cs = wrapper._chip_slot(slot)
        device.prefill_slots({cs: prompt})
        toks[slot] = [wrapper.sampler.from_logits(slot, params[slot], table[int(prompt[-1])])[0]]
    drafts = [[] for _ in range(n)]
    steps_run = 0
    while min(len(t) for t in toks.values()) < 24:
        start = torch.full((n,), -1)
        tokens = torch.zeros(n, dtype=torch.long)
        for s in range(users):
            start[s] = len(prompts[s]) + len(toks[s]) - 1
            tokens[s] = toks[s][-1]
        emitted, drafts = wrapper.spec_decode_forward(
            tokens, start, drafts, sampling_params=_vllm_params(params), enable_trace=False
        )
        steps_run += 1
        for s in range(users):
            toks[s] += emitted[s]
    verifier = wrapper._spec_steps[False].verifiers[k]
    assert all(kind == "sampled" for kind, _ in verifier.calls)
    assert wrapper._spec_steps[False].sampled_steps == steps_run
    for s in range(users):
        got = toks[s][:24]
        if params[s].greedy:
            want = [got[0]] + _bigram_greedy(table, got[0], 23)
        else:
            sampler = TokenSampler(BIGRAM_VOCAB)
            first = sampler.from_logits(s, params[s], table[int(prompts[s][-1])])[0]
            want = [first] + _plain_run(table, first, 23, sampler, slot=s, params=params[s])
        assert got == want, f"request {s}"
    assert steps_run < 23, "drafts were accepted"


def test_wrapper_all_greedy_steps_keep_the_greedy_verify_call(monkeypatch):
    """With sampling params that are all greedy the verify step is called as before (no sampling argument)."""
    wrapper, device, _ = _wrapper(monkeypatch, k=2, make_verifier=_bigram_verifier)
    n = ROWS * COLS
    prompt = _prompts([5])[0]
    device.prefill_slots({0: prompt})
    start = torch.full((n,), -1)
    start[0] = len(prompt)
    tokens = torch.zeros(n, dtype=torch.long)
    tokens[0] = 3
    wrapper.spec_decode_forward(tokens, start, None, sampling_params=_vllm_params([UserParams()]))
    assert wrapper._spec_steps[False].verifiers[2].calls == [("greedy", [])]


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

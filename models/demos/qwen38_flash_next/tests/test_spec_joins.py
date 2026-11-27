# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Joins into a running speculative generation (generate_speculative(joins=...), upstream item 8 "join as a 0-draft
row"), on the host: no device.

The stand-in device keeps each slot's context (its prompt and the inputs it kept): a prefill sets only its own slots,
a verify step's picks follow each slot's own context, a commit keeps the kept inputs. So a join that disturbed a
running user, a pick read from the wrong slot or a slot reused before its user finished shows up as tokens that
differ from plain greedy decoding. The device side (prefill_slots of one slot while the others keep their state, the
MTP head's first pair for that slot alone, mid-run with verify traces captured) is not run here.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt.spec_policy import KByLive, SpecPolicy, StepCost
from models.demos.qwen38_flash_next.tt.speculative import GivenDrafter, SpeculativeBatch

ROWS, COLS = 2, 4
VOCAB = 101


def _f(ctx):
    """The stand-in target's greedy next token after a context (it depends on the last two tokens)."""
    return (3 * int(ctx[-1]) + int(ctx[-2]) + 1) % VOCAB


def _greedy(prompt, n, eos=None):
    """Plain greedy decoding: n tokens, or up to an EOS (then padded with it, as Generation.tokens)."""
    ctx, out = [int(t) for t in prompt], []
    while len(out) < n:
        t = _f(ctx)
        out.append(t)
        ctx.append(t)
        if t == eos:
            break
    return out + [out[-1]] * (n - len(out))


class _Device:
    """Per-slot state of the stand-in model: ctx[slot] = its prompt + kept inputs; last[slot] = its last emitted token
    as the MTP head saw it (the first token after mtp_first_draft, the pick after the kept inputs after a commit)."""

    def __init__(self, wrong_chain=False, max_seq_len=1 << 20):
        self.ctx, self.last = {}, {}
        self.max_seq_len = max_seq_len
        self.prefills, self.first_drafts = [], []
        self.wrong_chain = wrong_chain

    def prefill_slots(self, prompts):
        self.prefills.append(sorted(prompts))
        logits = {}
        for s, p in prompts.items():
            self.ctx[s] = [int(t) for t in p]
            self.last.pop(s, None)
            logits[s] = torch.nn.functional.one_hot(torch.tensor(_f(self.ctx[s])), VOCAB).float()
        return logits

    def mtp_first_draft(self, tokens, active):
        drafts = torch.zeros(ROWS, COLS, dtype=torch.long)
        slots = []
        for r, c in torch.as_tensor(active).nonzero().tolist():
            s = r * COLS + c
            t = int(tokens[r, c])
            self.last[s] = t
            drafts[r, c] = _f(self.ctx[s] + [t])
            slots.append(s)
        self.first_drafts.append(sorted(slots))
        return drafts

    def context_room(self):
        """As Qwen38FlashNextModel.context_room: a slot's position is its context's length (prompt + kept inputs)."""
        room = torch.full((ROWS, COLS), self.max_seq_len - 1, dtype=torch.long)
        for s, ctx in self.ctx.items():
            room[divmod(s, COLS)] -= len(ctx)
        return room


class _Verifier:
    """OnePassVerifier's interface on _Device: picks from each slot's own context, MTP drafts that are right (the
    chain wrong from depth 2 with wrong_chain), commit keeps the kept inputs."""

    def __init__(self, device, k):
        self.device, self.k = device, k
        self.drafts = None
        self.taken = []  # per step: {slot: inputs taken}
        self._pending = None

    def verify(self, tokens, active):
        dev, k = self.device, self.k
        assert tuple(tokens.shape) == (ROWS, COLS, k + 1)
        picks = torch.zeros(ROWS, COLS, k + 1, dtype=torch.long)
        self.drafts = torch.zeros(ROWS, COLS, k + 1, dtype=torch.long)
        taken = {}
        for r in range(ROWS):
            for c in range(COLS):
                n = int(active[r, c].sum())
                if n == 0:
                    continue
                assert bool(active[r, c, :n].all()), "the inputs a slot takes are a prefix"
                s = r * COLS + c
                assert s in dev.ctx, f"verify of slot {s} before its prefill"
                assert len(dev.ctx[s]) + n - 1 < dev.max_seq_len, f"slot {s}: an input past max_seq_len"
                taken[s] = n
                ctx = list(dev.ctx[s])
                for t in range(n):
                    ctx.append(int(tokens[r, c, t]))
                    picks[r, c, t] = _f(ctx)
                    self.drafts[r, c, t] = _f(ctx + [int(picks[r, c, t])])
        self.taken.append(taken)
        self._pending = (tokens.clone(), taken, picks)
        return picks

    def commit(self, kept):
        tokens, taken, picks = self._pending
        self._pending = None
        for s, n in taken.items():
            r, c = divmod(s, COLS)
            a = int(kept[r, c])
            assert 1 <= a <= n, f"slot {s} keeps {a} of {n} inputs"
            self.device.ctx[s] += tokens[r, c, :a].tolist()
            self.device.last[s] = int(picks[r, c, a - 1])

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        depth = self.k if depth is None else depth
        out = torch.zeros(ROWS, COLS, depth, dtype=torch.long)
        for r, c in torch.as_tensor(active).nonzero().tolist():
            s = r * COLS + c
            ctx = self.device.ctx[s] + [self.device.last[s], int(first[r, c])]
            out[r, c, 0] = int(first[r, c])
            for d in range(1, depth):
                t = _f(ctx)
                out[r, c, d] = (t + 1) % VOCAB if self.device.wrong_chain else t
                ctx.append(int(out[r, c, d]))
        return out


def _generator(monkeypatch, mtp=False, eos=(), wrong_chain=False, max_seq_len=1 << 20):
    from models.demos.qwen38_flash_next.tt import generator as gen_module

    device = _Device(wrong_chain, max_seq_len)
    verifiers = {}

    def make_verifier(model, k):
        verifiers[k] = _Verifier(device, k)
        return verifiers[k]

    monkeypatch.setattr(gen_module, "OnePassVerifier", make_verifier)
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        vocab=VOCAB,
        slots=SimpleNamespace(),
        mtp=object() if mtp else None,
        device_sampler=None,
        prefill_slots=device.prefill_slots,
        mtp_first_draft=device.mtp_first_draft,
        settle_gdn_slots=lambda: None,
        context_room=device.context_room,
    )
    gen = gen_module.Qwen38FlashNextGenerator(model, eos_token_ids=eos)

    def prefill_forward(prompts):  # the slots path of the real one: earlier users end
        gen.slots = gen_module.user_slots(len(prompts), ROWS, COLS)
        gen.last_prefill_path = "slots"
        logits = device.prefill_slots(dict(zip(gen.slots, prompts)))
        return torch.stack([logits[s] for s in gen.slots])

    gen.prefill_forward = prefill_forward
    return gen, device, verifiers


def _prompts(seeds, length=6):
    """Prompts that repeat their own greedy cycle now and then, so prompt-lookup drafts sometimes hit."""
    out = []
    for s in seeds:
        p = [s, (s * 5 + 2) % VOCAB]
        p += _greedy(p, length)
        out.append(torch.tensor(p + p[2:5]))
    return out


# ------------------------------------------------------------------------------------------------ host pieces
def test_join_slot_fills_rows_first_and_skips_running_users():
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    g = Qwen38FlashNextGenerator.__new__(Qwen38FlashNextGenerator)
    g.model = SimpleNamespace(rows=ROWS, cols=COLS)
    assert g.join_slot(set()) == 0
    assert g.join_slot({0}) == 4  # row 1, column 0: up to `rows` users share column 0
    assert g.join_slot({0, 4}) == 1
    assert g.join_slot(set(range(ROWS * COLS))) is None


def test_a_joined_user_without_drafts_is_a_0_draft_row():
    batch = SpeculativeBatch(2, 3)
    batch.start([[1, 2, 3, 1, 2], [7, 8]], [3, 9])
    u = batch.add_user([40, 41], 42, GivenDrafter())  # an MTP join whose head has made no draft yet
    assert u == 2
    batch.verify_inputs(width=3)
    takes = batch.input_activity(torch.tensor([True, True, True]))
    assert takes[2].tolist() == [True, False, False, False]  # input 0 only: a plain decode step's input
    assert takes[0].tolist() == [True] * 4  # prompt lookup: "1 2 3" occurred before, followed by 1 2 3
    assert int(batch.last[2]) == 42
    lookup = batch.add_user([5, 6, 5], 6)  # a lookup join drafts from its own prompt at once
    batch.verify_inputs(width=3)
    assert batch.draft_counts[lookup] == 2  # "6" occurred before, followed by 5 6


def test_policy_add_user_starts_at_the_prior():
    p = SpecPolicy([1, 2, 3], prior=(0.9, 0.8, 0.7))
    p.start(2)
    p.update([3, 3], [0, 0])
    assert p.add_user() == 2
    assert p.acceptance[2].tolist() == pytest.approx([0.9, 0.8, 0.7])
    assert p.acceptance.shape == (3, 3)
    KByLive("1-8:2").add_user()  # the static policy has nothing per user


def test_fixed_shape_traces_cost_the_same_at_any_live_count():
    """Our verify traces carry all 32 slots' rows (inactive slots compute): trace_users makes the cost independent of
    the live count, so the width choice depends on acceptance alone."""
    fixed = StepCost(trace_users=32)
    assert fixed.ms(3, 1) == fixed.ms(3, 32) == StepCost().ms(3, 32)
    assert StepCost().ms(3, 1) < StepCost().ms(3, 32)  # the row-bucket model (default)
    p = SpecPolicy([1, 2, 3, 4], cost=fixed, hold_steps=1)
    p.start(32)
    few, full = torch.zeros(32, dtype=torch.bool), torch.ones(32, dtype=torch.bool)
    few[:2] = True
    assert p.best(few)[0] == p.best(full)[0]


# ------------------------------------------------------------------------------------------------ the loop
@pytest.mark.parametrize("k", [1, 3])
def test_lookup_joins_are_greedy_and_take_free_slots_rows_first(monkeypatch, k):
    gen, device, verifiers = _generator(monkeypatch)
    prompts = _prompts([3, 10, 17])
    joins = [(0, _prompts([30])[0]), (2, _prompts([41])[0]), (5, _prompts([55])[0])]
    n = 14
    result = gen.generate_speculative(prompts, n, k, stop_at_eos=False, joins=joins)
    everyone = prompts + [p for _, p in joins]
    assert result.tokens.shape == (len(everyone), n)
    for u, p in enumerate(everyone):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    log = gen.last_spec_stats["joins"]
    # batch users at user_slots(3) = 0, 4, 1; joins take the next free slots in row-first order: 5, 2, 6
    assert [j["slot"] for j in log] == [5, 2, 6]
    assert [j["user"] for j in log] == [3, 4, 5]
    assert [j["step"] for j in log][0] == 0 and all(j["step"] >= s for j, (s, _) in zip(log, joins))
    # every join is a prefill of its own slot alone, after the batch's
    assert device.prefills == [[0, 1, 4], [5], [2], [6]]
    assert len(gen.last_spec_stats["active_steps"]) == len(everyone)
    assert sorted(gen.slots) == [0, 1, 2, 4, 5, 6]


@pytest.mark.parametrize("wrong_chain", [False, True])
def test_mtp_joins_are_greedy_and_start_with_their_first_draft(monkeypatch, wrong_chain):
    gen, device, verifiers = _generator(monkeypatch, mtp=True, wrong_chain=wrong_chain)
    prompts = _prompts([3, 10])
    joins = [(1, _prompts([30])[0]), (3, _prompts([44])[0])]
    n, k = 16, 3
    result = gen.generate_speculative(prompts, n, k, stop_at_eos=False, drafter="mtp", joins=joins)
    everyone = prompts + [p for _, p in joins]
    for u, p in enumerate(everyone):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    log = gen.last_spec_stats["joins"]
    slots = [j["slot"] for j in log]
    assert slots == [1, 5]  # after 0 and 4
    # the head's first pair of the batch, then of each join's slot alone
    assert device.first_drafts == [[0, 4]] + [[s] for s in slots]
    steps = verifiers[k].taken
    for j in log:  # a join's first step: input 0 and the head's first draft
        assert steps[j["step"]][j["slot"]] == 2
        assert j["step"] == 0 or j["slot"] not in steps[j["step"] - 1]  # the slot was free before
    if not wrong_chain:  # right drafts: the running users keep taking full steps
        assert all(n_in == k + 1 for s, n_in in steps[0].items())


def test_a_join_waits_for_a_free_slot_and_reuses_a_finished_users_slot(monkeypatch):
    prompts = _prompts(range(3, 3 + ROWS * COLS))  # the whole mesh
    eos = _greedy(prompts[0], 3)[2]  # user 0 ends after 3 tokens
    gen, device, _ = _generator(monkeypatch, eos=(eos,))
    join = _prompts([77])[0]
    n = 12
    result = gen.generate_speculative(prompts, n, 2, joins=[(0, join)])
    for u, p in enumerate(prompts + [join]):
        assert result.tokens[u].tolist() == _greedy(p, n, eos), f"user {u}"
    (j,) = gen.last_spec_stats["joins"]
    # no slot was free at step 0: the join took the slot of the first user to finish, once it had
    finished = [u for u, row in enumerate(result.tokens.tolist()[: len(prompts)]) if eos in row]
    assert j["step"] > 0
    assert j["slot"] in [(u % ROWS) * COLS + u // ROWS for u in finished]  # user u's slot (user_slots)
    assert sorted(gen.slots) == list(range(ROWS * COLS))  # each slot listed once, with its last user


def test_joins_after_every_user_finished_still_run(monkeypatch):
    gen, device, _ = _generator(monkeypatch)
    prompts = _prompts([3])
    join = _prompts([20])[0]
    result = gen.generate_speculative(prompts, 4, 2, stop_at_eos=False, joins=[(50, join)])
    assert result.tokens[1].tolist() == _greedy(join, 4)
    (j,) = gen.last_spec_stats["joins"]
    assert j["slot"] == 0  # the batch's only user had finished: its slot is the first free one


def test_joins_with_a_step_policy(monkeypatch):
    gen, device, _ = _generator(monkeypatch)
    prompts = _prompts([3, 10])
    joins = [(1, _prompts([30])[0]), (2, _prompts([31])[0])]
    policy = SpecPolicy([1, 2, 3], cost=StepCost(trace_users=ROWS * COLS), hold_steps=1)
    n = 12
    result = gen.generate_speculative(prompts, n, drafter="lookup", policy=policy, joins=joins)
    for u, p in enumerate(prompts + [p for _, p in joins]):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    assert policy.acceptance.shape[0] == 4


@pytest.mark.parametrize("drafter", ["lookup", "mtp"])
def test_users_at_the_end_of_their_context_take_fewer_drafts_and_stop_there(monkeypatch, drafter):
    """A user whose context ends inside a step's k + 1 inputs takes only the drafts that fit, down to its last token
    alone (a plain step), and stops once its context is full; the verifier (asserts every taken input is inside
    max_seq_len) never sees a later one. The other user keeps its full steps."""
    k = 3
    short, long_ = _prompts([3]), _prompts([10], length=14)
    max_seq_len = 24  # long_'s 19 prompt tokens leave positions 19..23: 5 inputs, 6 tokens out
    gen, device, verifiers = _generator(monkeypatch, mtp=drafter == "mtp", max_seq_len=max_seq_len)
    n = 12
    result = gen.generate_speculative(short + long_, n, k, stop_at_eos=False, drafter=drafter)
    assert result.tokens[0].tolist() == _greedy(short[0], n)
    fits = max_seq_len - long_[0].numel() + 1  # its tokens in: the first from the prefill, one per position left
    assert result.tokens[1].tolist()[:fits] == _greedy(long_[0], fits)
    assert len(device.ctx[gen.slots[1]]) == max_seq_len  # every position used, none past it
    last_step = max(i for i, taken in enumerate(verifiers[k].taken) if gen.slots[1] in taken)
    assert verifiers[k].taken[last_step][gen.slots[1]] < k + 1  # the last step took fewer inputs than k + 1


def test_a_failing_step_loop_turns_gc_back_on(monkeypatch, expect_error):
    """The step loop runs with Python GC off; an exception inside it must not leave GC off for the process."""
    import gc

    gen, device, verifiers = _generator(monkeypatch)

    def failing_verify(self, tokens, active):
        assert not gc.isenabled(), "the loop runs with GC off"
        raise RuntimeError("verify failed")

    monkeypatch.setattr(_Verifier, "verify", failing_verify)
    assert gc.isenabled()
    try:
        with expect_error(RuntimeError, "verify failed"):
            gen.generate_speculative(_prompts([3]), 4, 2, stop_at_eos=False)
        assert gc.isenabled()
    finally:
        gc.enable()

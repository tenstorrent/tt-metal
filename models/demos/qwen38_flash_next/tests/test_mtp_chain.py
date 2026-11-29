# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Chained MTP drafts on device (plan S5, tt/mtp.py MtpChain, Qwen38FlashNextModel.mtp_chain_drafts) on the host: the
chaining logic and the per-user draft limits, without a device.

- the depth plan: which users run each depth (their limits), which source row each user's input residual comes from
  (row a of the verify pass at depth 2, the previous depth's residual after; the first draft's after a prefill) and
  the one-hot select that picks it;
- run_chain: depth d's input tokens are depth d - 1's drafts, a user past its limit is not run, the chain stops when
  nobody runs a depth;
- mtp_chain_drafts on a stand-in model: depth d at each user's position + d - 2, the select switched to the chain
  residual from depth 3, the head's block sum saved before and put back after the chain (also when a depth fails).
- the chain fed on device (spec_device_feedback): run_chain_deferred assembles the same drafts as run_chain from the
  same per-depth device drafts, mtp_chain_drafts(deferred=...) launches every depth before one read, and
  spec_trace.DeviceChain writes depth 2's tokens once and per depth only positions, a replay and a device copy.
The device drafts against the CPU chain (tests/mtp_reference.chained_draft_logits): tests/test_galaxy_mtp.py, not run.
"""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.mtp import (
    chain_activity,
    chain_depths,
    chain_select_host,
    chain_source_rows,
    run_chain,
    run_chain_deferred,
)

ROWS, COLS = 2, 4  # mesh rows, users per mesh row (the Galaxy: 8 x 4)


def test_depths_and_activity_follow_each_users_limit():
    active = torch.tensor([[True, True, True, False], [True, True, True, True]])
    limits = torch.tensor([[4, 1, 2, 4], [3, 0, 4, 2]])
    takes = chain_activity(active, limits, k=4)
    assert list(chain_depths(4)) == [2, 3, 4] and tuple(takes.shape) == (3, ROWS, COLS)
    for i, d in enumerate(chain_depths(4)):
        assert torch.equal(takes[i], active & (limits >= d)), f"depth {d}"
    assert chain_activity(active, limits, k=1).numel() == 0  # k = 1: no chain


@pytest.mark.parametrize("from_verify", [True, False])
def test_select_picks_each_users_source_row(from_verify):
    k = 3
    kept = torch.tensor([[1, 4, 2, 3], [3, 1, 4, 2]])
    source = chain_source_rows(kept, COLS, k, from_verify)
    select = chain_select_host(source, COLS, k)
    assert tuple(select.shape) == (ROWS, COLS, 1, 1, COLS, (k + 2) * COLS)
    g = torch.Generator().manual_seed(1)
    verify_rows = torch.randn(ROWS, (k + 1) * COLS, 8, generator=g)  # token-major: row t * COLS + c
    residual = torch.randn(ROWS, COLS, 8, generator=g)
    for r in range(ROWS):
        picked = select[r, 0, 0, 0] @ torch.cat([verify_rows[r], residual[r]])
        for c in range(COLS):
            want = verify_rows[r, (kept[r, c] - 1) * COLS + c] if from_verify else residual[r, c]
            assert torch.equal(picked[c], want), f"mesh row {r}, user {c}"
        for chip in range(COLS):  # every chip of the mesh row holds the row's select
            assert torch.equal(select[r, chip], select[r, 0])


def test_source_rows_refuse_a_kept_count_outside_the_pass(expect_error):
    with expect_error(AssertionError, "outside"):
        chain_source_rows(torch.tensor([[0, 1, 1, 1]]), COLS, 3, from_verify=True)


def test_run_chain_feeds_each_depth_the_previous_drafts_and_respects_limits():
    k = 4
    first = torch.arange(ROWS * COLS).reshape(ROWS, COLS) + 100
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    active[1, 3] = False
    limits = torch.tensor([[4, 1, 2, 3], [4, 4, 0, 4]])
    calls = []

    def depth_step(d, tokens, takes):
        calls.append((d, tokens.clone(), takes.clone()))
        return tokens * 10 + d  # a draft that names its input and depth

    drafts = run_chain(first, active, limits, k, depth_step)
    assert tuple(drafts.shape) == (ROWS, COLS, k)
    assert [d for d, _, _ in calls] == [2, 3, 4]
    assert torch.equal(calls[0][1], first)  # depth 2 takes draft 1
    for d, tokens, takes in calls[1:]:
        assert torch.equal(tokens, drafts[..., d - 2])  # depth d takes depth d - 1's drafts
    for r in range(ROWS):
        for c in range(COLS):
            depth = min(k, int(limits[r, c])) if active[r, c] else 1  # the deepest draft the user ran
            want = [int(first[r, c])]
            for d in range(2, depth + 1):
                want.append(want[-1] * 10 + d)
            got = drafts[r, c].tolist()
            assert got[: len(want)] == want, f"user ({r}, {c})"
            assert got[len(want) :] == [want[-1]] * (k - len(want))  # past the limit: never taken, repeated


def test_run_chain_stops_when_nobody_runs_a_depth():
    calls = []
    limits = torch.full((ROWS, COLS), 2)
    run_chain(
        torch.zeros(ROWS, COLS, dtype=torch.long),
        torch.ones(ROWS, COLS, dtype=torch.bool),
        limits,
        4,
        lambda d, tokens, takes: calls.append(d) or tokens,
    )
    assert calls == [2]


# --------------------------------------------------------------------------- mtp_chain_drafts on a stand-in model
class _Chain:
    def __init__(self, log):
        self.log = log

    def write_select(self, source):
        self.log.append(("select", source.clone()))

    def save_block_sum(self):
        self.log.append(("save",))

    def restore_block_sum(self):
        self.log.append(("restore",))


def _model(k, position, log):
    return SimpleNamespace(
        cols=COLS,
        mtp_chains={k: _Chain(log)},
        slots=SimpleNamespace(position=position.clone()),
        _chain_depth_eager=None,
        # The head's block sum from its selected prefix slot into the live sum, before the chain saves and reads it.
        settle_mtp_block_sum=lambda: log.append(("settle",)),
        write_chain_state=lambda positions, takes: log.append(("state", positions.clone(), takes.clone())),
        rows=ROWS,
    )


@pytest.mark.parametrize("from_verify", [True, False])
def test_chain_drafts_positions_selects_and_block_sum(from_verify):
    k, log = 3, []
    position = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])
    model = _model(k, position, log)
    kept = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    active[0, 1] = False  # not a user of this step: any kept count
    kept[0, 1] = 0
    limits = torch.full((ROWS, COLS), k)
    depths = []

    def runner(chain, tokens, takes, positions):
        depths.append(len(depths) + 2)
        d = depths[-1]
        log.append(("depth", d))
        assert torch.equal(positions[takes], (position + d - 2)[takes]), f"depth {d}: positions"
        return tokens + 1

    first = torch.zeros(ROWS, COLS, dtype=torch.long)
    drafts = Qwen38FlashNextModel.mtp_chain_drafts(model, first, kept, active, limits, k, from_verify, runner)
    assert drafts[active].tolist() == [[0, 1, 2]] * int(active.sum())
    names = [e[0] for e in log]
    if from_verify:  # depth 2 from the verify rows, then the chain residual
        assert names == ["select", "settle", "save", "depth", "select", "depth", "restore"]
        assert torch.equal(log[0][1], chain_source_rows(torch.where(active, kept, 1), COLS, k, True))
        assert torch.equal(log[4][1], chain_source_rows(kept, COLS, k, False))
    else:  # after a first draft: the chain residual from depth 2 on
        assert names == ["select", "settle", "save", "depth", "depth", "restore"]
        assert torch.equal(log[0][1], chain_source_rows(kept, COLS, k, False))


def test_chain_puts_the_block_sum_back_when_a_depth_fails(expect_error):
    k, log = 3, []
    model = _model(k, torch.zeros(ROWS, COLS, dtype=torch.long), log)

    def runner(*_):
        raise RuntimeError("device")

    ones = torch.ones(ROWS, COLS, dtype=torch.long)
    with expect_error(RuntimeError, "device"):
        Qwen38FlashNextModel.mtp_chain_drafts(
            model, ones, ones, ones.bool(), torch.full((ROWS, COLS), k), k, True, runner
        )
    assert [e[0] for e in log][-1] == "restore"


# --------------------------------------------------------------------------- generate_speculative with MTP chains
VOCAB = 97


def _next(token):
    """The stand-in target's greedy next token."""
    return (token * 7 + 3) % VOCAB


class _FakeVerifier:
    """OnePassVerifier's interface: greedy picks of a deterministic target, MTP drafts that guess right unless
    wrong_depth names a depth the chain gets wrong."""

    def __init__(self, model, k, wrong_depth=None):
        self.model, self.k, self.wrong_depth = model, k, wrong_depth
        self.drafts = None
        self.chain_calls = []

    def verify(self, tokens, active):
        picks = _next(tokens)
        self.drafts = _next(picks)  # the head's draft after pick j: right
        return picks

    def commit(self, kept):
        pass

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        self.chain_calls.append((from_verify, limits.clone(), active.clone()))
        self.depths = getattr(self, "depths", []) + [self.k if depth is None else depth]

        def depth_step(d, tokens, takes):
            out = _next(tokens)
            return (out + 1) % VOCAB if d == self.wrong_depth else out

        return run_chain(first, active, limits, self.k if depth is None else depth, depth_step)


def _generator(monkeypatch, k, wrong_depth=None):
    from models.demos.qwen38_flash_next.tt import generator as gen_module

    verifiers = []

    def make_verifier(model, k):
        verifiers.append(_FakeVerifier(model, k, wrong_depth))
        return verifiers[-1]

    monkeypatch.setattr(gen_module, "OnePassVerifier", make_verifier)
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        vocab=VOCAB,  # the generator's host sampler (TokenSampler) takes it
        slots=SimpleNamespace(),
        mtp=object(),
        mtp_first_draft=lambda first, live: _next(first),
        settle_gdn_slots=lambda: None,
        context_room=lambda: torch.full((ROWS, COLS), 1 << 20),  # no context end in these tests
    )
    gen = gen_module.Qwen38FlashNextGenerator(model)

    def prefill_forward(prompts):
        gen.slots = gen_module.user_slots(len(prompts), ROWS, COLS)
        gen.last_prefill_path = "slots"
        last = torch.tensor([int(p[-1]) for p in prompts])
        return torch.nn.functional.one_hot(_next(last), VOCAB).float()

    gen.prefill_forward = prefill_forward
    return gen, verifiers


def _greedy(prompt, n):
    out, t = [], int(prompt[-1])
    for _ in range(n):
        t = _next(t)
        out.append(t)
    return out


@pytest.mark.parametrize("k, wrong_depth", [(1, None), (3, None), (4, 3), (3, 2)])
def test_generate_speculative_with_chained_mtp_drafts_is_greedy(monkeypatch, k, wrong_depth):
    """The tokens equal plain greedy decoding with any chain (right or wrong at a depth); a right chain takes
    ceil((n - 1) / (k + 1)) verify steps; every chain after the first draft runs from the verify rows, with each user's
    tokens left - 1 as its limit and only the users still generating."""
    gen, verifiers = _generator(monkeypatch, k, wrong_depth)
    prompts = [torch.tensor([5 + u, 9 + u]) for u in range(5)]
    n = 12
    result = gen.generate_speculative(prompts, n, k, stop_at_eos=False, drafter="mtp")
    for u, p in enumerate(prompts):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    (verifier,) = verifiers
    if wrong_depth is None:
        assert result.decode_steps == -(-(n - 1) // (k + 1))
    if k == 1:
        assert not verifier.chain_calls
        return
    assert verifier.chain_calls[0][0] is False and all(c[0] for c in verifier.chain_calls[1:])
    for _, limits, active in verifier.chain_calls:
        assert bool((limits[active] <= n - 2).all())  # tokens left - 1, after at least the first token


class _CyclingPolicy:
    """A step policy that changes width every step (2, 4, 3, ...)."""

    widths = [2, 3, 4]
    max_width = 4

    def start(self, n_users):
        self.i = 0

    def choose(self, live, limits=None):
        self.i += 1
        return (2, 4, 3)[(self.i - 1) % 3]

    def update(self, offered, accepted, active=None):
        pass

    def summary(self):
        return {}


@pytest.mark.parametrize("wrong_depth", [None, 2])
def test_mtp_drafts_with_a_changing_step_width_are_greedy_and_chain_from_the_last_step(monkeypatch, wrong_depth):
    """With a step policy, each step's drafts come from the chain of the verifier that ran the previous step (its rows
    are the chain's source), as deep as the next step's width; the tokens still equal plain greedy decoding."""
    gen, verifiers = _generator(monkeypatch, 4, wrong_depth)
    prompts = [torch.tensor([5 + u, 9 + u]) for u in range(5)]
    n = 20
    result = gen.generate_speculative(prompts, n, stop_at_eos=False, drafter="mtp", policy=_CyclingPolicy())
    for u, p in enumerate(prompts):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    by_k = {v.k: v for v in verifiers}
    assert sorted(by_k) == [2, 3, 4]
    # Step i runs at width w_i; the drafts for step i + 1 come from w_i's chain with depth w_{i + 1}.
    widths = [(2, 4, 3)[i % 3] for i in range(result.decode_steps)]
    for i, (w, w_next) in enumerate(zip(widths, widths[1:])):
        assert w_next in getattr(by_k[w], "depths", []), f"step {i}: no depth-{w_next} chain on the width-{w} verifier"


# --------------------------------------------------------------------------- the chain fed on device (S1)
@pytest.mark.parametrize("seed", range(6))
def test_deferred_chain_assembles_the_same_drafts_as_the_host_chain(seed):
    """The same per-depth device drafts give the same chain whether each depth is read back (run_chain) or every
    depth is launched before one read (run_chain_deferred); limits, inactive users and an early stop included."""
    gen = torch.Generator().manual_seed(seed)
    k = 4
    first = torch.randint(0, VOCAB, (ROWS, COLS), generator=gen)
    active = torch.rand(ROWS, COLS, generator=gen) > 0.2
    limits = torch.randint(0, k + 1, (ROWS, COLS), generator=gen)
    device = {d: torch.randint(0, VOCAB, (ROWS, COLS), generator=gen) for d in range(2, k + 1)}

    host = run_chain(first, active, limits, k, lambda d, tokens, takes: device[d])
    launched, reads = [], []

    def enqueue(d, takes):
        assert not reads, "a depth launched after the read"
        launched.append(d)

    def collect(depths):
        reads.append(list(depths))
        return [device[d] for d in depths]

    deferred = run_chain_deferred(first, active, limits, k, enqueue, collect)
    assert torch.equal(deferred, host)
    takes = chain_activity(active, limits, k)
    assert launched == [d for d in chain_depths(k) if takes[: d - 1].any(dim=(1, 2)).all()]
    assert len(reads) == (1 if launched else 0)


class _Deferred:
    """mtp_chain_drafts' deferred runner, recording what it is asked to do."""

    def __init__(self, log, outs, device_positions=False):
        self.log, self.outs, self.device_positions = log, outs, device_positions

    def start(self, chain, first, active):
        self.log.append(("start", first.clone()))

    def enqueue(self, chain, depth, takes, positions):
        self.log.append(("enqueue", depth, positions.clone()))

    def collect(self, depths):
        self.log.append(("collect", list(depths)))
        return [self.outs[d] for d in depths]


def test_chain_drafts_with_device_positions_write_every_depth_once():
    """With the depths' position packs built on device (DeviceChain.device_positions): one write of every depth's
    positions and takes before depth 2 (write_chain_state), and no select write between depths (the chain trace
    switches to the residual itself)."""
    k, log = 3, []
    position = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])
    model = _model(k, position, log)
    kept = torch.full((ROWS, COLS), 2)
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    active[1, 3] = False
    limits = torch.full((ROWS, COLS), k)
    limits[0, 0] = 2  # takes depth 2, not depth 3
    outs = {2: torch.full((ROWS, COLS), 6), 3: torch.full((ROWS, COLS), 7)}
    Qwen38FlashNextModel.mtp_chain_drafts(
        model, torch.full((ROWS, COLS), 5), kept, active, limits, k, True, deferred=_Deferred(log, outs, True)
    )
    names = [e[0] for e in log]
    assert names == ["select", "settle", "save", "state", "start", "enqueue", "enqueue", "collect", "restore"]
    _, positions, takes = log[3]
    want_takes = chain_activity(active, limits, k)
    assert torch.equal(takes, want_takes)
    for d in (2, 3):
        assert torch.equal(positions[d - 2], torch.where(want_takes[d - 2], position + d - 2, position)), f"depth {d}"
    assert bool(takes[0, 0, 0]) and not bool(takes[1, 0, 0]) and not takes[:, 1, 3].any()


def test_chain_drafts_on_device_launch_every_depth_then_read_once():
    k, log = 3, []
    position = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])
    model = _model(k, position, log)
    kept = torch.full((ROWS, COLS), 2)
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    limits = torch.full((ROWS, COLS), k)
    first = torch.full((ROWS, COLS), 5)
    outs = {2: torch.full((ROWS, COLS), 6), 3: torch.full((ROWS, COLS), 7)}
    drafts = Qwen38FlashNextModel.mtp_chain_drafts(
        model, first, kept, active, limits, k, True, deferred=_Deferred(log, outs)
    )
    assert drafts[0, 0].tolist() == [5, 6, 7]
    names = [e[0] for e in log]
    # depth 2 from the verify rows, the switch to the chain residual before depth 3, one read after both depths
    assert names == ["select", "settle", "save", "start", "enqueue", "select", "enqueue", "collect", "restore"]
    assert torch.equal(log[3][1], first)
    for entry, d in ((log[4], 2), (log[6], 3)):
        assert entry[1] == d and torch.equal(entry[2], position + d - 2)
    assert log[7][1] == [2, 3]


def test_device_chain_writes_tokens_once_and_reads_once(monkeypatch):
    """spec_trace.DeviceChain: depth 2's input tokens written once (feed_token_ids), then per depth the replay and the
    copy of its drafts into its slot (no host write, no wait); one wait and the reads at the end."""
    from models.demos.qwen38_flash_next.tt import spec_trace

    log = []
    monkeypatch.setattr(
        spec_trace.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid))
    )
    monkeypatch.setattr(spec_trace.ttnn, "copy", lambda src, dst: log.append(("copy", src, dst)))
    monkeypatch.setattr(spec_trace.ttnn, "record_event", lambda mesh, cq: "event")
    monkeypatch.setattr(spec_trace.ttnn, "event_synchronize", lambda event: log.append(("wait",)))

    class Ids:
        def replayed(self):
            log.append(("ids replayed",))

    width_of = {2: 512, 3: 1024}  # a chain may cross a QSA width between depths
    model = SimpleNamespace(
        mesh=None,
        mtp_depth_ids=["slot2", "slot3"],
        feed_token_ids=lambda tokens, ids, active: log.append(("feed", tokens.clone())),
        decode_width=lambda takes, positions: width_of[int(positions.max())],
        chain_drafts_host=lambda n: log.append(("read", n)) or [1, 2][-n:],
    )
    entries = {
        w: {"chain": f"trace{w}", "chain_inputs": None, "chain_outputs": (None, None, f"ids{w}")} for w in (512, 1024)
    }
    trace = SimpleNamespace(model=model, traces=entries, chain_token_ids=Ids(), capture_all=None)
    chain = spec_trace.DeviceChain(trace)
    first = torch.zeros(ROWS, COLS, dtype=torch.long)
    chain.start(None, first, None)
    chain.enqueue(None, 2, None, torch.full((ROWS, COLS), 2))
    chain.enqueue(None, 3, None, torch.full((ROWS, COLS), 3))
    assert ("wait",) not in log, "no wait before the last depth"
    assert chain.collect([2, 3]) == [1, 2]
    # No host write and no copy per depth (the trace builds the depth's pack from the chain state and pushes its drafts
    # on the device stack); one wait and one read of every depth's drafts at the end.
    assert [e[0] for e in log] == ["feed", "replay", "ids replayed", "replay", "ids replayed", "wait", "read"]
    assert log[1][1] == "trace512" and log[3][1] == "trace1024" and log[6] == ("read", 2)
    assert chain.reads == 1


def test_the_chain_state_is_one_4d_row_block_per_chip(monkeypatch):
    """_chain_state_host: fp32 [rows, cols, depths, STATE_WIDTH] sharded on (rows, cols), so chip (r, c) holds a 4D
    [1, 1, depths, STATE_WIDTH] block (the chain trace slices it with 4D begins; a 5D tensor failed on the Galaxy,
    2026-11-27)."""
    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.decode_pack_device import STATE_WIDTH

    seen = {}
    monkeypatch.setattr(model_module.ttnn, "ShardTensor2dMesh", lambda mesh, mesh_shape, dims: ("shard", dims))
    monkeypatch.setattr(
        model_module.ttnn, "from_torch", lambda t, **kw: seen.update(shape=tuple(t.shape), **kw) or "host"
    )
    model = SimpleNamespace(rows=ROWS, cols=COLS, mesh=None)
    state = torch.zeros(ROWS, COLS, 3, STATE_WIDTH)
    assert Qwen38FlashNextModel._chain_state_host(model, state) == "host"
    assert seen["shape"] == (ROWS, COLS, 3, STATE_WIDTH) and seen["mesh_mapper"] == ("shard", (0, 1))


def test_the_drafts_stack_reads_every_depth_at_once(monkeypatch, expect_error):
    """chain_drafts_host: the stack [depths, cols] per chip (every chip of a row the row's ids), composed over the mesh
    as (rows * depths, cols * cols) -> the last n depths' drafts [rows, cols], oldest first."""
    from models.demos.qwen38_flash_next.tt import model as model_module

    depths = 3
    drafts = torch.arange(ROWS * depths * COLS).reshape(ROWS, depths, COLS)  # [row, depth, user]
    composed = drafts[:, :, None, :].expand(ROWS, depths, COLS, COLS).reshape(ROWS * depths, COLS * COLS).clone()
    monkeypatch.setattr(model_module.ttnn, "ConcatMesh2dToTensor", lambda *a, **kw: None)
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda t, mesh_composer=None: composed)
    model = SimpleNamespace(rows=ROWS, cols=COLS, mesh=None, mtp_drafts_stack=SimpleNamespace(shape=(depths, COLS)))
    model._row_chips_host = lambda t: None  # the every-chip read (the one-chip read: test_one_chip_row_reads)
    got = Qwen38FlashNextModel.chain_drafts_host(model, 2)
    assert len(got) == 2 and torch.equal(got[0], drafts[:, 1]) and torch.equal(got[1], drafts[:, 2])
    composed[0, COLS] += 1  # chip 1 of row 0 disagrees
    with expect_error(RuntimeError, "disagree"):
        Qwen38FlashNextModel.chain_drafts_host(model, 2)


# --------------------------------------------------------------------------- the host loop's slot grids
def _recording_generator(monkeypatch, k, wrong_depth, eos):
    """_generator whose verifiers record every step's grids (tokens, activity; kept) and whose EOS set is eos."""
    gen, verifiers = _generator(monkeypatch, k, wrong_depth)
    gen.eos_token_ids = list(eos)
    log = []
    verify = _FakeVerifier.verify

    def recording_verify(self, tokens, active):
        log.append(("verify", tokens.clone(), active.clone()))
        return verify(self, tokens, active)

    monkeypatch.setattr(_FakeVerifier, "verify", recording_verify)
    monkeypatch.setattr(_FakeVerifier, "commit", lambda self, kept: log.append(("commit", kept.clone())))
    return gen, log


# sha256 of the digest below as the per-user Python loops gave it (2026-11-27, before the index tensors).
# Re-recorded with joins (2026-11-27): a finished user gives up its slot (it can take a join), so its chip's grid
# entries are those of an empty chip from then on; every user's tokens are unchanged (asserted above the digest).
HOST_LOOP_GOLDEN = {
    ("mtp", 3, 2): "e4056b771f61da8e49892ef1a300be50a902ae7d343cf47cbe8ecaea7880726d",
    ("lookup", 3, None): "73cc10346780053b942dd97c91481701e92a2e846fb01145030da90ba243559c",
    ("mtp", 4, None): "0b40ee3a50e2111b9f416119a737af0fabe8b747ebc3d8a2bb4ce44a03dbc1e6",
}


@pytest.mark.parametrize("drafter, k, wrong_depth", sorted(HOST_LOOP_GOLDEN, key=str))
def test_the_host_loop_grids_and_stats(monkeypatch, drafter, k, wrong_depth):
    """generate_speculative's per-step grids on a 2 x 4 mesh with 7 users at user_slots (scattered, one chip empty):
    nothing at the empty chip, and the tokens, steps, per-user stats and every grid the verifier got equal the values
    the per-user Python loops gave (golden, recorded before the loops became index tensors)."""
    eos = [_greedy([2 * 4 + 1], 6)[-1]]  # user 4's sixth token: it stops early, the others run to max_new_tokens
    gen, log = _recording_generator(monkeypatch, k, wrong_depth, eos)
    prompts = [torch.tensor([5 + u, 2 * u + 1]) for u in range(7)]
    result = gen.generate_speculative(prompts, 14, k, drafter=drafter)
    empty = sorted(set(range(ROWS * COLS)) - set(gen.slots))
    assert empty, "one chip without a user"
    for entry in log:
        for grid in entry[1:]:
            assert not grid.reshape(ROWS * COLS, -1)[empty].any(), f"{entry[0]}: a value at an empty chip"
    digest = {
        "tokens": result.tokens.tolist(),
        "steps": result.decode_steps,
        "finished": result.finished,
        # The golden predates the per-depth counts (Task 143): they are checked below, the rest against the golden.
        "stats": {key: v for key, v in gen.last_spec_stats.items() if key not in DEPTH_STATS},
        "grids": [[g.long().flatten().tolist() for g in entry[1:]] for entry in log],
    }
    stats = gen.last_spec_stats
    assert len(stats["acceptance_by_depth"]) == len(stats["depth_reached"]) == k
    assert sum(stats["accepted"]) == round(
        sum(a * r for a, r in zip(stats["acceptance_by_depth"], stats["depth_reached"]))
    )
    for u, p in enumerate(prompts):
        want = _greedy(p, 14)
        if u == 4:  # stopped at its EOS: the EOS repeats after it
            stop = want.index(eos[0]) + 1
            want = want[:stop] + [eos[0]] * (14 - stop)
        assert digest["tokens"][u] == want, f"user {u}"
    assert result.finished == [False] * 4 + [True] + [False] * 2
    assert hashlib.sha256(repr(digest).encode()).hexdigest() == HOST_LOOP_GOLDEN[(drafter, k, wrong_depth)], digest


DEPTH_STATS = ("acceptance_by_depth", "depth_reached")


def test_slot_index_tensors_address_each_users_chip(expect_error):
    from models.demos.qwen38_flash_next.tt.generator import slot_index_tensors, user_slots

    slots = user_slots(7, ROWS, COLS)
    rows, cols = slot_index_tensors(slots, COLS)
    assert [(int(r), int(c)) for r, c in zip(rows, cols)] == [divmod(s, COLS) for s in slots]
    with expect_error(AssertionError, "two users on one chip"):
        slot_index_tensors([1, 3, 1], COLS)


def test_one_chip_row_reads(monkeypatch):
    """_row_chips_host reads chip (r, 0) of every mesh row (mesh order r * cols + c) and stacks them; off: None."""
    from models.demos.qwen38_flash_next.tt import model as model_module

    chips = [torch.full((1, 3), 10 * r + c) for r in range(ROWS) for c in range(COLS)]
    monkeypatch.setattr(model_module.ttnn, "get_device_tensors", lambda t: chips)
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda t: t)
    model = SimpleNamespace(rows=ROWS, cols=COLS, row_reads_one_chip=True)
    got = Qwen38FlashNextModel._row_chips_host(model, "t")
    assert torch.equal(got, torch.stack([torch.full((1, 3), 10 * r) for r in range(ROWS)]))
    model.row_reads_one_chip = False
    assert Qwen38FlashNextModel._row_chips_host(model, "t") is None


# --------------------------------------------- TEN-152: one chain depth with the prologue / the shard argmax
class _T:
    """A stand-in device tensor: a name and a buffer of its own."""

    _next = 0

    def __init__(self, name, shape=(1, 1, 1, 8)):
        self.name, self.shape = name, tuple(shape)
        _T._next += 1
        self._addr = _T._next

    def buffer_address(self):
        return self._addr

    def __repr__(self):
        return self.name


def _chain_depth_model(monkeypatch, log, prologue, shard_argmax, depths=2):
    from models.demos.qwen38_flash_next.tt import model as model_module

    def flat(args):  # tensors of the call, a list argument (concat's) flattened
        out = []
        for a in args:
            out += [t for t in a if isinstance(t, _T)] if isinstance(a, list) else [a] if isinstance(a, _T) else []
        return out

    def op(name):
        return lambda *args, **kw: log.append((name, *flat(args))) or _T(name)

    for name in ("concat", "matmul", "slice"):
        monkeypatch.setattr(model_module.ttnn, name, op(name))
    monkeypatch.setattr(model_module.ttnn, "copy", lambda src, dst: log.append(("copy", src, dst)))
    monkeypatch.setattr(model_module.ttnn, "deallocate", lambda t: log.append(("free", t)))
    monkeypatch.setattr(model_module, "build_pack_device", lambda ops, row, layout, packed: log.append(("build",)))

    def decode_pass(inputs, owned, packed=None, ngram=True):
        log.append(("unpack", packed, ngram))
        return SimpleNamespace(ids_device="ids")

    def logits(h, tokens, step, ids=None, residual_out=None):
        log.append(("head", h, residual_out))
        return _T("logits")

    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        chain_prologue=prologue,
        chain_shard_argmax=shard_argmax,
        mtp_chain_packs=_T("packs", (1, 1, depths, 8)),
        mtp_chain_state=_T("state", (1, 1, depths, 64)),
        mtp_drafts_stack=_T("stack"),
        mtp=SimpleNamespace(logits=logits),
        pack_ops=lambda: None,
        pack_layout=lambda: None,
        _decode_pass=decode_pass,
        _greedy_device=lambda lg: log.append(("greedy", lg)) or (_T("idx"), _T("val"), _T("rm")),
        _resolve_greedy_device=lambda idx, val: log.append(("merge",)) or _T("merged"),
        shard_argmax_ids=lambda lg: log.append(("shard_argmax", lg)) or _T("shard ids"),
        _push_drafts=lambda ids: log.append(("push", ids)),
        _advance_chain_packs=lambda: log.append(("shift packs",)),
        _advance_chain_state=lambda: log.append(("shift state",)),
    )
    chain = SimpleNamespace(rows=_T("rows"), residual=_T("residual"), select=_T("select"), select_residual=_T("sres"))
    inputs = SimpleNamespace(packed=_T("packed"), token_ids=SimpleNamespace(tensor=_T("token ids")))
    return model, chain, inputs


def _names(log):
    return [e[0] for e in log]


def test_a_depth_after_the_prologue_unpacks_its_pack_row_and_reads_the_residual(monkeypatch):
    """chain_prologue (on by default): no pack build, no concat + select matmul, no select switch per depth; the pass
    unpacks row 0 of mtp_chain_packs (no n-gram field: the head has no PLE layer), the head reads chain.residual as it is
    and writes its layer output back into it, the packs shift up one."""
    log = []
    model, chain, inputs = _chain_depth_model(monkeypatch, log, prologue=True, shard_argmax=False)
    idx, val, ids = Qwen38FlashNextModel.mtp_chain_device(model, inputs, chain, feedback=True, device_positions=True)
    names = _names(log)
    assert "build" not in names and "concat" not in names and "matmul" not in names and "shift state" not in names
    assert log[0] == ("slice", model.mtp_chain_packs)
    unpack = next(e for e in log if e[0] == "unpack")
    assert unpack[1].name == "slice" and unpack[2] is False
    head = next(e for e in log if e[0] == "head")
    assert head[1] is chain.residual and head[2] is chain.residual
    assert ("free", chain.residual) not in log  # the persistent residual is not freed
    assert ("copy", chain.select_residual, chain.select) not in log
    assert names.index("shift packs") < names.index("copy")  # then the ids into the next depth's token ids
    assert ("copy", ids, inputs.token_ids.tensor) in log and ("push", ids) in log
    assert idx.name == "idx" and ids.name == "merged"


def test_a_one_depth_chain_unpacks_the_packs_themselves(monkeypatch):
    """With one depth the whole-range slice is the packs tensor itself (ttnn.slice returns it): not freed."""
    from models.demos.qwen38_flash_next.tt import model as model_module

    log = []
    model, chain, inputs = _chain_depth_model(monkeypatch, log, prologue=True, shard_argmax=False, depths=1)
    monkeypatch.setattr(model_module.ttnn, "slice", lambda t, *a: t)
    Qwen38FlashNextModel.mtp_chain_device(model, inputs, chain, feedback=True, device_positions=True)
    assert ("free", model.mtp_chain_packs) not in log
    assert next(e for e in log if e[0] == "unpack")[1] is model.mtp_chain_packs


def test_a_depth_without_the_prologue_builds_its_pack_and_selects(monkeypatch):
    """QWEN38_CHAIN_PROLOGUE=0: the depth as before TEN-152 (the pack from row 0 of the chain state, the concat +
    select matmul, the state shift and the select switch)."""
    log = []
    model, chain, inputs = _chain_depth_model(monkeypatch, log, prologue=False, shard_argmax=False)
    Qwen38FlashNextModel.mtp_chain_device(model, inputs, chain, feedback=True, device_positions=True)
    names = _names(log)
    assert names[:3] == ["slice", "build", "free"]
    assert next(e for e in log if e[0] == "unpack")[1] is None  # inputs.packed
    assert "concat" in names and "matmul" in names and "shift state" in names and "shift packs" not in names
    assert ("copy", chain.select_residual, chain.select) in log
    head = next(e for e in log if e[0] == "head")
    assert head[1].name == "matmul"


def test_the_shard_argmax_feeds_the_ids_without_the_merge(monkeypatch):
    log = []
    model, chain, inputs = _chain_depth_model(monkeypatch, log, prologue=True, shard_argmax=True)
    idx, val, ids = Qwen38FlashNextModel.mtp_chain_device(model, inputs, chain, feedback=True, device_positions=True)
    names = _names(log)
    assert "greedy" not in names and "merge" not in names and "shard_argmax" in names
    assert idx is None and val is None and ids.name == "shard ids"
    assert ("copy", ids, inputs.token_ids.tensor) in log and ("push", ids) in log


def test_without_feedback_the_shard_argmax_is_not_used(monkeypatch):
    """The eager chain (host merge of the candidates) keeps the candidates whatever the switch."""
    log = []
    model, chain, inputs = _chain_depth_model(monkeypatch, log, prologue=False, shard_argmax=True)
    idx, val = Qwen38FlashNextModel.mtp_chain_device(model, inputs, chain)
    assert idx.name == "idx" and val.name == "val" and "shard_argmax" not in _names(log)
    assert "build" not in _names(log)  # no device positions: the host wrote the pack


def test_the_prologue_builds_every_depths_pack_and_selects_depth_2s_residual(monkeypatch):
    from models.demos.qwen38_flash_next.tt import model as model_module

    log = []
    model, chain, _ = _chain_depth_model(monkeypatch, log, prologue=True, shard_argmax=False)
    monkeypatch.setattr(
        model_module, "build_pack_from_bits", lambda ops, state, layout: log.append(("build", state)) or _T("built")
    )
    Qwen38FlashNextModel.chain_prologue_device(model, chain)
    assert log[0] == ("build", model.mtp_chain_state)  # every depth's state row in one build
    assert log[1][0] == "copy" and log[1][2] is model.mtp_chain_packs
    concat = next(e for e in log if e[0] == "concat")
    assert concat[1:] == (chain.rows, chain.residual)
    matmul = next(e for e in log if e[0] == "matmul")
    assert matmul[1] is chain.select
    assert log[-2][0] == "copy" and log[-2][2] is chain.residual  # the selected rows into the residual


def test_the_chain_packs_shift_up_with_the_zero_pack_last(monkeypatch):
    from models.demos.qwen38_flash_next.tt import model as model_module

    log = []
    _chain_depth_model(monkeypatch, log, prologue=True, shard_argmax=False)
    seen = {}
    monkeypatch.setattr(model_module.ttnn, "slice", lambda t, b, e: seen.update(slice=(b, e)) or _T("rest"))
    monkeypatch.setattr(model_module.ttnn, "concat", lambda parts, dim: seen.update(concat=(parts, dim)) or _T("cat"))
    model = SimpleNamespace(mtp_chain_packs=_T("packs", (1, 1, 3, 96)), _chain_pack_zero=_T("zero", (1, 1, 1, 96)))
    Qwen38FlashNextModel._advance_chain_packs(model)
    assert seen["slice"] == ((0, 0, 1, 0), (1, 1, 3, 96))
    parts, dim = seen["concat"]
    assert dim == 2 and parts[1] is model._chain_pack_zero
    assert log[-2][0] == "copy" and log[-2][2] is model.mtp_chain_packs


def test_the_chain_prologue_replays_before_the_depths(monkeypatch):
    """SlotVerifyTrace._enqueue_chain: settle, save, the prologue (after the accept wrote the state and the select),
    then each depth's replay; DeviceChain.start replays it after the first tokens."""
    from models.demos.qwen38_flash_next.tt import spec_trace

    log = []
    monkeypatch.setattr(
        spec_trace.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid))
    )
    model = SimpleNamespace(
        mesh=None,
        args=SimpleNamespace(max_seq_len=1 << 20),
        settle_mtp_block_sum=lambda: log.append(("settle",)),
        decode_width=lambda active, positions: 512,
    )
    chain = SimpleNamespace(
        save_block_sum=lambda: log.append(("save",)), restore_block_sum=lambda: log.append(("restore",))
    )
    trace = spec_trace.SlotVerifyTrace.__new__(spec_trace.SlotVerifyTrace)
    trace.model, trace.chain, trace.k = model, chain, 3
    trace.chain_prologue, trace.chain_prologue_trace = True, "prologue"
    trace.traces = {512: {"chain": "chain512"}}
    trace.chain_token_ids = SimpleNamespace(replayed=lambda: None)
    start = torch.zeros(ROWS, COLS, dtype=torch.long)
    trace._enqueue_chain(trace._chain_plan(start, torch.ones(ROWS, COLS, dtype=torch.bool)))
    assert log == [("settle",), ("save",), ("replay", "prologue"), ("replay", "chain512"), ("replay", "chain512")] + [
        ("restore",)
    ]
    log.clear()
    trace.chain_prologue = False  # QWEN38_CHAIN_PROLOGUE=0: no prologue
    trace._enqueue_chain(trace._chain_plan(start, torch.ones(ROWS, COLS, dtype=torch.bool)))
    assert ("replay", "prologue") not in log

    trace.chain_prologue = True
    model.feed_token_ids = lambda first, ids, active: log.append(("feed",))
    log.clear()
    spec_trace.DeviceChain(trace).start(chain, start, None)
    assert log == [("feed",), ("replay", "prologue")]


@pytest.mark.parametrize("enabled", [True, False])
def test_the_fuse_projections_take_the_1d_config_at_one_tile_row(monkeypatch, enabled):
    """QWEN38_MTP_FC_CONFIG (off by default): fc_embedding / fc_hidden on DECODE_CONFIGS["mtp_fc"] at a chain depth's 4
    and 16 rows; the MTP verify pass's fc_hidden (4 streams x 16 rows = 64) keeps the default program, as does every
    call with the switch off."""
    import ttnn
    from models.demos.qwen38_flash_next.tt import mtp as mtp_module

    seen = []
    monkeypatch.setattr(
        mtp_module.ttnn, "linear", lambda x, w, program_config, compute_kernel_config: seen.append(program_config)
    )
    head = mtp_module.Qwen38MtpHead.__new__(mtp_module.Qwen38MtpHead)
    head.fc_config, head.fuse_compute, head.grid = enabled, None, ttnn.CoreCoord(12, 10)
    w = SimpleNamespace(shape=(1, 1, 2560, 2560), dtype=ttnn.bfloat16)
    for rows in (4, 16, 64):
        head._fc(SimpleNamespace(shape=(1, 1, rows, 2560)), w)
    if enabled:
        assert all(isinstance(c, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig) for c in seen[:2])
        assert seen[0].compute_with_storage_grid_size.x == 10 and seen[0].in0_block_w == 10
        assert seen[2] is None
    else:
        assert seen == [None, None, None]

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The device token feedback (TEN-111, run_config.RunConfig.device_token_feedback) on the host.

The decode token ids leave the packed token inputs (token_pack) for one persistent tensor (slots.DecodeTokenIds) that
every QSA width's trace shares; each step merges its greedy ids on device and copies them there
(Qwen38FlashNextModel._resolve_greedy_device), the host reads only those ids (DecodeStepOutputs.greedy) and records
them, and writes ids only when the next step's differ on an active lane (Qwen38FlashNextModel.feed_token_ids).

Checked with fake device writes and a fake replay that writes "device" ids: every replay embeds the caller's tokens
(the same as the old path), a greedy loop writes no ids after its first step (across a width switch too), a sampled
lane, a joining user or a step whose greedy ids were not read makes the host write, an inactive lane's id does not,
the tensor is allocated once before the widths' inputs, and the switch off keeps the ids inside token_pack and the host
merge. A random serving schedule (simultaneous slot replacements, a new request whose first id is the one the tensor
already holds, users leaving and joining, sampled lanes, steps whose ids are not read, QSA width changes both ways)
never embeds a stale id on an active lane. The device merge's op sequence runs on fake mesh tensors (torch ops with the layout rules the ops have on
device) and equals the host merge; its torch emulation (greedy_merge_device_emulation) equals today's host merge
(greedy_merge_host, _greedy_host) and torch.argmax of the full logits on random logits, planted ties (in a part, across
chips, on part boundaries) and padded vocabulary columns."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt import slot_trace as slot_trace_module
from models.demos.qwen38_flash_next.tt.model import (
    FP32_EXACT_INTEGERS,
    Qwen38FlashNextModel,
    greedy_merge_device_emulation,
    greedy_merge_host,
    greedy_part_starts,
)
from models.demos.qwen38_flash_next.tt.run_config import RunConfig
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.slots import DecodePack, DecodeTokenIds, SlotDecodeInputs, SlotTable

NARROW, WIDE = 64, 128
VOCAB = 1000  # the fake embedding table's rows (token ids are checked against it)
EMBED_DIM = 3  # the fake PLE layer's n-gram embedding width per user
PLE_LAYER = 1
# The real vocabulary and its split over a mesh row's 4 chips (tt/model.py: lm_head sharded on the vocab dim, each chip
# a contiguous quarter; 248,320 = 4 x 62,080, no padding added by the model).
REAL_VOCAB, ROW_CHIPS = 248_320, 4


class FakeDeviceTensor:
    """A device tensor of the fake writes: the last host data written into it."""

    def __init__(self, data, log):
        self.data, self.freed, self.log = data, False, log


@pytest.fixture
def device_writes(monkeypatch):
    """ttnn writes recorded in order: ("alloc", what) / ("write", what), what the field name or "token_ids"."""
    log = []

    def to_device(host, mesh, **kw):
        log.append(("alloc", host.name))
        return FakeDeviceTensor(host.data.clone(), log)

    def copy(host, t, **kw):
        assert not t.freed, "write into a freed tensor"
        log.append(("write", host.name))
        t.data = host.data.clone()

    def deallocate(t):
        if isinstance(t, FakeDeviceTensor):
            t.freed = True

    monkeypatch.setattr(ttnn, "to_device", to_device)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "deallocate", deallocate)
    # A packed host tensor without a mesh: the packed rows themselves.
    monkeypatch.setattr(DecodePack, "host_tensor", lambda self, mesh, values: _Host("token_packed", self.host(values)))
    return log


class _Host:
    """A host tensor handed to a fake write, named after what it is written into."""

    def __init__(self, name, data):
        self.name, self.data = name, data


class FakePLELayer:
    """A PLE layer as token_fields reads it: its n-gram embeddings follow the tokens and advance a context."""

    def __init__(self):
        self.layer_idx = PLE_LAYER
        self.ple = object()
        self.ngram = SimpleNamespace(dtype=None, cfg=SimpleNamespace(embed_dim=EMBED_DIM))
        self.lookups = 0

    def decode_ngram_values(self, tokens, active):
        self.lookups += 1
        values = tokens[..., None].float() + torch.arange(EMBED_DIM) / 4 + self.lookups
        return torch.where(active[..., None], values, 0.0).to(torch.bfloat16)


class TokenModel:
    """The parts of Qwen38FlashNextModel that write a decode step's token inputs (decode_token_inputs, the real code),
    on fake device writes."""

    decode_token_inputs = Qwen38FlashNextModel.decode_token_inputs
    feed_token_ids = Qwen38FlashNextModel.feed_token_ids
    token_pack = Qwen38FlashNextModel.token_pack
    token_fields = Qwen38FlashNextModel.token_fields
    _check_tokens = Qwen38FlashNextModel._check_tokens
    _ple_layers = Qwen38FlashNextModel._ple_layers

    def __init__(self, feedback, ple=True, rows=2, cols=2):
        self.rows, self.cols = rows, cols
        self.mesh = None
        self.device_token_feedback = feedback
        self.embedding = SimpleNamespace(shape=(1, 1, VOCAB, 8))
        self.layers = [FakePLELayer()] if ple else []
        self._token_pack = None

    def _token_ids(self, tokens, on_device=True):
        assert not on_device, "the token ids are written into an existing tensor"
        return _Host("token_ids", tokens.to(torch.int32))


def _tokens(*values, rows=2, cols=2):
    return torch.tensor(values, dtype=torch.long).reshape(rows, cols)


ALL = torch.ones(2, 2, dtype=torch.bool)


def test_the_switch_is_on_by_default_and_reads_its_variable():
    assert RunConfig().device_token_feedback
    assert not RunConfig.from_env({"QWEN38_DEVICE_TOKEN_FEEDBACK": "0"}).device_token_feedback


def test_off_the_ids_stay_in_the_packed_token_inputs(device_writes):
    model = TokenModel(feedback=False)
    inputs = SlotDecodeInputs()
    tokens = _tokens(5, 6, 7, 8)
    model.decode_token_inputs(tokens, ALL, inputs)
    pack = model.token_pack()
    assert list(pack.fields) == ["ids", f"ngram.{PLE_LAYER}"]
    offset, width = pack.fields["ids"]
    packed = inputs.token_packed.data[:, :, 0, offset : offset + width]  # chip (r, c): the tokens of mesh row r
    assert torch.equal(packed, tokens[:, None, :].expand(2, 2, 2).to(torch.int32))
    assert inputs.token_ids.tensor is None and inputs.token_ids.writes == 0
    assert device_writes == [("alloc", "token_packed")]


def test_on_the_ids_have_their_own_tensor_and_the_rest_of_the_pack_is_unchanged(device_writes):
    off, on = TokenModel(feedback=False), TokenModel(feedback=True)
    tokens = _tokens(5, 6, 7, 8)
    old, new = SlotDecodeInputs(), SlotDecodeInputs()
    off.decode_token_inputs(tokens, ALL, old)
    on.decode_token_inputs(tokens, ALL, new)
    assert list(on.token_pack().fields) == [f"ngram.{PLE_LAYER}"]
    assert torch.equal(new.token_ids.tensor.data, tokens.to(torch.int32)), "the ids as _token_ids lays them out"
    o_off, w = off.token_pack().fields[f"ngram.{PLE_LAYER}"]
    o_on, _ = on.token_pack().fields[f"ngram.{PLE_LAYER}"]
    same = torch.equal(old.token_packed.data[..., o_off : o_off + w], new.token_packed.data[..., o_on : o_on + w])
    assert same, "the n-gram embeddings are packed the same way"
    assert new.writes == 1 and new.token_ids.writes == 1, "one write for the n-gram embeddings, one for the ids"


def test_the_ids_are_written_only_when_they_change(device_writes):
    model = TokenModel(feedback=True)
    inputs = SlotDecodeInputs()
    steps = [_tokens(1, 2, 3, 4), _tokens(1, 2, 3, 4), _tokens(1, 2, 3, 9), _tokens(1, 2, 3, 9), _tokens(0, 2, 3, 9)]
    written = []
    for tokens in steps:
        before = inputs.token_ids.writes
        model.decode_token_inputs(tokens, ALL, inputs)
        written.append(inputs.token_ids.writes - before)
        assert torch.equal(inputs.token_ids.tensor.data.long(), tokens), "the tensor always holds the step's ids"
        assert torch.equal(inputs.token_ids.held, tokens), "the record is what the tensor holds"
    assert written == [1, 0, 1, 0, 1]
    assert model.layers[0].lookups == len(steps), "the n-gram embeddings are looked up every step"
    inputs.token_ids.invalidate()
    model.decode_token_inputs(steps[-1], ALL, inputs)
    assert inputs.token_ids.writes == 4, "after an invalidation the same ids are written again"


def test_a_failed_ids_write_leaves_the_record_unknown(device_writes, monkeypatch, expect_error):
    model = TokenModel(feedback=True)
    inputs = SlotDecodeInputs()
    model.decode_token_inputs(_tokens(1, 2, 3, 4), ALL, inputs)

    write = ttnn.copy_host_to_device_tensor

    def failing(host, t, **kw):
        if host.name == "token_ids":
            raise RuntimeError("write failed")
        write(host, t, **kw)

    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", failing)
    with expect_error(RuntimeError, "write failed"):
        model.decode_token_inputs(_tokens(5, 6, 7, 8), ALL, inputs)
    assert inputs.token_ids.held is None, "the tensor may hold either step's ids: unknown"
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", write)
    assert model.feed_token_ids(_tokens(1, 2, 3, 4), inputs.token_ids, ALL), "the first step's ids are written again"


def test_only_the_active_lanes_ids_are_compared(device_writes):
    """An inactive lane's id does not enter the step: a different one there writes nothing; a lane that becomes
    active (a user that joined after its prefill) with another id writes all of them."""
    model = TokenModel(feedback=True)
    inputs = SlotDecodeInputs()
    model.decode_token_inputs(_tokens(1, 2, 3, 4), ALL, inputs)
    waiting = torch.tensor([[True, False], [True, True]])
    assert not model.feed_token_ids(_tokens(1, 99, 3, 4), inputs.token_ids, waiting)
    assert model.feed_token_ids(_tokens(1, 99, 3, 4), inputs.token_ids, ALL), "the lane joined with another id"
    assert torch.equal(inputs.token_ids.tensor.data.long(), _tokens(1, 99, 3, 4))


def test_without_ple_layers_there_is_no_packed_token_tensor(device_writes):
    model = TokenModel(feedback=True, ple=False)
    inputs = SlotDecodeInputs()
    model.decode_token_inputs(_tokens(1, 2, 3, 4), ALL, inputs)
    assert not model.token_pack().fields and "token_packed" not in inputs.tensors
    assert device_writes == [("alloc", "token_ids")]


def test_an_eager_steps_inputs_free_their_own_ids_a_traces_do_not(device_writes):
    model = TokenModel(feedback=True)
    own = SlotDecodeInputs()
    model.decode_token_inputs(_tokens(1, 2, 3, 4), ALL, own)
    tensor = own.token_ids.tensor
    own.free()
    assert tensor.freed and own.token_ids.tensor is None
    shared = DecodeTokenIds()
    widths = [SlotDecodeInputs(token_ids=shared) for _ in range(2)]
    model.decode_token_inputs(_tokens(1, 2, 3, 4), ALL, widths[0])
    for inputs in widths:
        inputs.free()
    assert shared.tensor is not None and not shared.tensor.freed, "the owner (SlotDecodeTrace) frees the shared ids"


def _device_greedy(ids):
    """The fake device's greedy pick from the ids a step embeds (any function of them will do)."""
    return (ids * 7 + 1) % VOCAB


class TraceModel(TokenModel):
    """TokenModel plus what SlotDecodeTrace captures and replays (as tests/test_decode_ahead.py's FakeModel): the QSA
    width follows the longest position, a step records which ids tensor it embeds and, with feedback, returns the ids
    output that the fake replay fills (_device_greedy) and greedy() reads."""

    decode_inputs = Qwen38FlashNextModel.decode_inputs

    def __init__(self, feedback):
        super().__init__(feedback)
        self.slots = SlotTable(self.rows, self.cols)
        self.args = SimpleNamespace(max_seq_len=1024)
        self.steps = []  # (width, the ids tensor the step embeds) per decode_slots_device call
        self.reads = []  # what greedy() read back: "device ids" / "host merge"
        self._warm_shapes = set()  # Qwen38FlashNextModel's warm program keys (SlotDecodeTrace.capture reads them)

    def _indexer(self):
        return None

    def decode_widths(self):
        return [NARROW, WIDE]

    def settle_gdn_slots(self):
        pass  # no speculative verify step here: nothing left in GDN prefix slots (SlotDecodeTrace settles first)

    def ensure_warm(self, keys):
        return keys

    def _mark_warm(self, keys):
        pass

    def warm_sampling_candidates(self, logits, logits_rm, greedy_ids=None):
        pass

    def decode_width(self, active, positions=None):
        at = self.slots.position if positions is None else positions
        return WIDE if int(torch.where(active, at, 0).max()) >= 100 else NARROW

    def decode_position_inputs(self, active, inputs=None, width=None, positions=None):
        at = self.slots.position if positions is None else positions
        inputs.positions, inputs.active, inputs.width = at.clone(), active.clone(), width
        inputs.write(self.mesh, "packed", _Host(f"packed {width}", at.clone()))
        return inputs

    def decode_slots_device(self, inputs):
        ids = inputs.token_ids.tensor if self.device_token_feedback else inputs.token_packed
        self.steps.append((inputs.width, ids))
        n = 5 if self.device_token_feedback else 4  # with feedback: + the merged greedy ids
        return tuple(FakeDeviceTensor(None, None) for _ in range(n))

    def _greedy_ids_host(self, ids):
        self.reads.append("device ids")
        return ids.data.long().clone()

    def _greedy_host(self, idx, val):
        self.reads.append("host merge")
        return torch.zeros(self.rows, self.cols, dtype=torch.long)


def _traced(model, monkeypatch):
    """A SlotDecodeTrace on model whose replays record the ids the shared tensor holds (what the step embeds) and, with
    feedback, write the device's greedy ids into it and into the trace's ids output -> (trace, embedded)."""
    embedded = []
    model.slots.start(range(4))
    trace = SlotDecodeTrace(model)
    monkeypatch.setattr(trace, "_save_state", lambda: [])  # no GDN / PLE device state to keep
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(ttnn, "begin_trace_capture", lambda mesh, cq_id: f"trace {len(trace.captured)}")
    monkeypatch.setattr(ttnn, "end_trace_capture", lambda mesh, trace_id, cq_id: None)
    monkeypatch.setattr(ttnn, "release_trace", lambda mesh, trace_id: None)
    view = SimpleNamespace(
        num_banks=1, total_bytes_allocated_per_bank=0, largest_contiguous_bytes_free_per_bank=1 << 40
    )
    monkeypatch.setattr(ttnn, "get_memory_view", lambda mesh, kind: view)
    monkeypatch.setattr(slot_trace_module, "dram_line", lambda mesh: "")

    def replay(mesh, trace_id, cq_id, blocking):
        if not model.device_token_feedback:
            embedded.append(None)
            return
        ids = trace.token_ids.tensor.data.long().clone()
        embedded.append(ids)
        (outputs,) = [out for tid, _, out in trace.traces.values() if tid == trace_id]
        greedy = _device_greedy(ids).to(torch.int32)
        outputs[4].data = greedy.clone()  # the step's ids output
        trace.token_ids.tensor.data = greedy.clone()  # and its copy into the shared ids (the feedback)

    monkeypatch.setattr(ttnn, "execute_trace", replay)
    monkeypatch.setattr(ttnn, "record_event", lambda mesh, cq_id: "replayed")
    monkeypatch.setattr(ttnn, "event_synchronize", lambda event: None)
    return trace, embedded


@pytest.fixture
def traced(device_writes, monkeypatch):
    model = TraceModel(feedback=True)
    trace, embedded = _traced(model, monkeypatch)
    return trace, model, embedded


def _greedy_loop(trace, tokens, active, steps):
    """steps greedy decode steps fed back as a generator does -> [(embedded-ids check, ids written)] per step."""
    written = []
    for _ in range(steps):
        before = trace.token_ids.writes
        nxt = trace.decode(tokens, active, greedy=True)
        written.append(trace.token_ids.writes - before)
        tokens = torch.where(active, nxt, tokens)
    return tokens, written


def test_one_ids_tensor_is_allocated_first_and_shared_by_every_width(traced, device_writes):
    trace, model, _ = traced
    trace._capture(NARROW, WIDE)
    allocs = [what for kind, what in device_writes if kind == "alloc"]
    assert allocs[0] == "token_ids" and allocs.count("token_ids") == 1, f"allocation order {allocs}"
    shared = trace.token_ids.tensor
    assert all(inputs.token_ids is trace.token_ids for _, inputs, _ in trace.traces.values())
    assert {id(ids) for _, ids in model.steps} == {id(shared)}, "every warm-up and capture step embeds the shared ids"
    assert trace.token_ids.held is None, "after the captures the ids are written again"


def test_a_greedy_loop_writes_ids_only_on_its_first_step(traced):
    """The generator's loop: each step's tokens are the greedy ids of the step before, read from the device and
    recorded; the host writes the first step's ids only, across a switch from the narrow trace to the wide one."""
    trace, model, embedded = traced
    model.slots.position[:] = torch.tensor([[95, 3], [0, 50]])
    trace.warm_up()
    first = _tokens(1, 2, 3, 4)
    widths = [model.decode_width(ALL, model.slots.position + k) for k in range(8)]
    assert widths[0] == NARROW and widths[-1] == WIDE, widths
    _, written = _greedy_loop(trace, first, ALL, 8)
    assert written == [1] + [0] * 7
    expected = [first]
    for _ in range(7):
        expected.append(_device_greedy(expected[-1]))
    assert all(torch.equal(e, x) for e, x in zip(embedded, expected)), "each replay embeds the previous greedy ids"
    assert model.reads == ["device ids"] * 8, "greedy() reads only the merged ids"
    assert [t["ids_written"] for t in trace.step_times] == written
    assert trace.split_summary()["ids_write_rate"] == 1 / 8
    assert all(t["writes"] == 1 for t in list(trace.step_times)[1:]), "steady: only the n-gram embeddings"


def test_the_host_writes_when_its_ids_differ_from_the_devices(traced):
    trace, model, embedded = traced
    trace.warm_up()
    tokens, _ = _greedy_loop(trace, _tokens(1, 2, 3, 4), ALL, 2)

    def step(tokens, active=ALL):
        before = trace.token_ids.writes
        nxt = trace.decode(tokens, active, greedy=True)
        assert torch.equal(embedded[-1][active], tokens[active]), "the replay embeds the caller's ids"
        return nxt, trace.token_ids.writes - before

    sampled = tokens.clone()
    sampled[1, 0] = 500  # one lane sampled another token than the greedy one (vLLM's non-greedy request)
    nxt, written = step(sampled)
    assert written == 1
    nxt, written = step(nxt)
    assert written == 0
    waiting = ALL.clone()
    waiting[0, 1] = False
    garbage = nxt.clone()
    garbage[0, 1] = 0  # a waiting lane: its id is not the device's, and does not matter
    nxt, written = step(garbage, waiting)
    assert written == 0
    joined = torch.where(waiting, nxt, torch.tensor(321))  # the lane's user joins: its first token from its prefill
    _, written = step(joined)
    assert written == 1


def test_steps_whose_greedy_ids_are_not_read_write_the_next_ids(traced):
    """Logits / sampling candidates read instead of greedy(): what the replay left in the tensor is not known, so the
    next step writes; a read of an older step's ids (after another replay) is not recorded."""
    trace, model, embedded = traced
    trace.warm_up()
    written = []
    for tokens in (_tokens(1, 2, 3, 4), _tokens(1, 2, 3, 4), _tokens(5, 6, 7, 8)):
        before = trace.token_ids.writes
        trace.decode_outputs(tokens, ALL)  # no greedy read
        written.append(trace.token_ids.writes - before)
        assert torch.equal(embedded[-1], tokens)
    assert written == [1, 1, 1], "the replays overwrite the ids: every step writes"
    old = trace.decode_outputs(_tokens(1, 2, 3, 4), ALL)
    trace.decode_outputs(_tokens(5, 6, 7, 8), ALL)
    stale = old.greedy()  # (the trace's outputs were overwritten: only the record matters here)
    assert trace.token_ids.held is None and stale is not None, "an older replay's ids are not recorded"


def _random_lanes(g, n_max=4):
    """1..n_max distinct lanes of the 2 x 2 grid, as a bool mask."""
    n = int(torch.randint(1, n_max + 1, (1,), generator=g))
    mask = torch.zeros(4, dtype=torch.bool)
    mask[torch.randperm(4, generator=g)[:n]] = True
    return mask.reshape(2, 2)


SCHEDULE_STEPS = 200
NARROW_POSITIONS = (0, 20)  # a new request's prompt lengths: every active user below 100 takes the narrow trace
WIDE_POSITIONS = (100, 140)  # a long request: the wide trace (TraceModel.decode_width)


@pytest.mark.parametrize("seed", range(8))
def test_a_serving_schedule_never_embeds_a_stale_id(traced, seed):
    """The shared ids tensor (one for every QSA width's trace) and its host record across what serving does between
    decode steps, in a random order: several slots replaced at once (new requests, their first ids from their
    prefill), a new request whose first id is exactly the one the tensor holds for its lane (the host writes nothing
    then), users leaving (their lanes idle, any id) and new users joining idle lanes, sampled lanes (the host's id is
    not the device's greedy id), steps whose ids are not read (the host samples from the logits / candidates), and
    long requests that switch the step to the wide trace and back. Every replay must embed the caller's ids on every
    active lane; the steps that write no ids must be steps where the record says the tensor holds them."""
    trace, model, embedded = traced
    g = torch.Generator().manual_seed(seed)

    def randint(lo, hi, shape=()):
        return torch.randint(lo, hi, shape, generator=g)

    model.slots.position[:] = randint(*NARROW_POSITIONS, (2, 2))
    trace.warm_up()
    active = ALL.clone()
    tokens = randint(0, VOCAB, (2, 2))
    events, widths, written = [], [], []
    for step in range(SCHEDULE_STEPS):
        event = int(randint(0, 7))
        if event == 0:  # simultaneous replacement: new requests in 1-4 slots, active or idle
            lanes = _random_lanes(g)
            tokens = torch.where(lanes, randint(0, VOCAB, (2, 2)), tokens)
            model.slots.position[lanes] = randint(*NARROW_POSITIONS, (int(lanes.sum()),))
            active |= lanes
        elif event == 1 and trace.token_ids.held is not None:  # a new request whose first id the tensor holds
            lane = divmod(int(randint(0, 4)), 2)
            tokens[lane] = trace.token_ids.held[lane]
            model.slots.position[lane] = int(randint(*NARROW_POSITIONS))
            active[lane] = True
        elif event == 2:  # users leave: their lanes go idle with any id
            lanes = _random_lanes(g, n_max=3)
            active &= ~lanes
            tokens = torch.where(lanes, randint(0, VOCAB, (2, 2)), tokens)
        elif event == 3:  # sampled lanes: the host's ids are not the device's greedy ids
            lanes = _random_lanes(g) & active
            tokens = torch.where(lanes, randint(0, VOCAB, (2, 2)), tokens)
        elif event == 4:  # a long request: the wide trace while it is active
            lane = divmod(int(randint(0, 4)), 2)
            tokens[lane] = int(randint(0, VOCAB))
            model.slots.position[lane] = int(randint(*WIDE_POSITIONS))
            active[lane] = True
        if not active.any():
            active[divmod(int(randint(0, 4)), 2)] = True  # a decode step has an active user
        events.append(event)
        widths.append(model.decode_width(active))
        holds = trace.token_ids.holds(tokens, active)
        before = trace.token_ids.writes
        if int(randint(0, 3)):  # the greedy ids read back (a greedy or device-sampled step)
            nxt = trace.decode(tokens, active, greedy=True)
        else:  # logits / candidates read instead: the host picks the next ids (here the device's greedy ones)
            trace.decode_outputs(tokens, active)
            nxt = _device_greedy(embedded[-1])
        written.append(trace.token_ids.writes - before)
        assert torch.equal(embedded[-1][active], tokens[active]), (
            f"step {step} (event {event}, width {widths[-1]}): embedded {embedded[-1].tolist()}, the caller's "
            f"{tokens.tolist()} on the active lanes {active.tolist()}"
        )
        assert written[-1] == int(not holds), f"step {step}: wrote {written[-1]} although the record held {holds}"
        tokens = torch.where(active, nxt, tokens)
    assert {NARROW, WIDE} <= set(widths), f"the schedule never switched widths: {set(widths)}"
    switches = sum(a != b for a, b in zip(widths, widths[1:]))
    assert switches >= 2, f"{switches} width switches"
    assert 0 in written and 1 in written, f"steps that skipped / made the ids write: {written}"
    assert {0, 2, 3, 4} <= set(events), f"events {sorted(set(events))}"


def test_switch_off_keeps_the_host_merge_and_the_packed_ids(device_writes, monkeypatch):
    model = TraceModel(feedback=False)
    trace, _ = _traced(model, monkeypatch)
    trace.warm_up()
    trace.decode(_tokens(1, 2, 3, 4), ALL, greedy=True)
    trace.decode(_tokens(1, 2, 3, 4), ALL, greedy=True)
    assert model.reads == ["host merge", "host merge"]
    assert trace.token_ids.tensor is None and trace.token_ids.writes == 0
    assert all(t["ids_written"] == 0 for t in trace.step_times)
    assert all(len(out) == 4 for _, _, out in trace.traces.values()), "no merged ids output"


def test_a_failed_capture_frees_the_shared_ids(traced, monkeypatch, expect_error):
    trace, model, _ = traced

    def failing_end(mesh, trace_id, cq_id):
        if len(trace.captured) == 1:
            raise RuntimeError("trace region full")

    monkeypatch.setattr(ttnn, "end_trace_capture", failing_end)
    with expect_error(RuntimeError, "capture of QSA width"):
        trace._capture(NARROW, WIDE)
    assert not trace.traces and trace.token_ids.tensor is None


def test_release_frees_the_shared_ids(traced):
    trace, _, _ = traced
    trace.warm_up()
    _greedy_loop(trace, _tokens(1, 2, 3, 4), ALL, 2)
    shared = trace.token_ids.tensor
    trace.release()
    assert shared.freed and trace.token_ids.tensor is None and trace.token_ids.held is None


# The device merge's ops on fake mesh tensors.


class MeshTensor:
    """A fake mesh tensor: data [mesh rows, mesh cols, *per-chip shape], with a layout and a dtype."""

    def __init__(self, data, layout, dtype):
        self.data, self.layout, self.dtype = data, layout, dtype
        self.freed = False

    def buffer_address(self):
        return id(self)


# The DRAM page alignment of row-major pages on Blackhole (noc_parameters.h NOC_DRAM_READ_ALIGNMENT_BYTES).
DRAM_PAGE_ALIGNMENT = 64
COMPOSITE_MANTISSA_BITS = 10  # what the fake keeps of an fp32 value through the composite all_gather (TF32-like)


def _drop_low_mantissa(x, bits=COMPOSITE_MANTISSA_BITS):
    """fp32 x with its mantissa rounded to `bits` bits (round to nearest even on the bit pattern)."""
    drop = 23 - bits
    b = x.float().view(torch.int32).to(torch.int64)
    half, mask = 1 << (drop - 1), (1 << drop) - 1
    low = b & mask
    up = (low > half) | ((low == half) & (((b >> drop) & 1) == 1))
    return (((b >> drop) + up.long()) << drop).to(torch.int32).view(torch.float32)


def _fake_mesh_ops(monkeypatch, tp_axis):
    """The ops _resolve_greedy_device uses, in torch on MeshTensor, with the layout each one needs on device (as
    upstream Flash-Next runs them): pad and all_gather on the ROW_MAJOR candidate columns, argmax and gather on
    ROW_MAJOR rows, typecast and the broadcast add on TILE. Precision as found on the Galaxy (2026-11-18): an all_gather
    of row-major pages that are not a multiple of the DRAM alignment takes ttnn's composite path, whose concat
    transposes the rows through a compute kernel that loses fp32 low mantissa bits (modelled: rounded to
    COMPOSITE_MANTISSA_BITS; uint32 stays exact); aligned pages are copied bit exactly. Returns the op log."""
    RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    log = []

    def all_gather(t, dim, cluster_axis, memory_config=None):
        assert cluster_axis == tp_axis and t.layout == RM and dim == 3
        cols = t.data.shape[1]
        data = t.data
        aligned = (data.shape[-1] * 4) % DRAM_PAGE_ALIGNMENT == 0
        if not aligned and t.dtype == ttnn.float32:
            data = _drop_low_mantissa(data)
        gathered = torch.cat([data[:, k] for k in range(cols)], dim=1 + dim)  # chip order along the row
        log.append("all_gather" if aligned else "all_gather composite")
        return MeshTensor(gathered[:, None].expand(-1, cols, *gathered.shape[1:]).clone(), RM, t.dtype)

    def pad(t, padding, value):
        assert t.layout == RM and all(p == (0, 0) for p in padding[:3])
        log.append("pad")
        return MeshTensor(torch.nn.functional.pad(t.data, (0, padding[3][1]), value=value), RM, t.dtype)

    def argmax(t, dim, keepdim):  # exact on fp32: the kernel compares bit patterns as integers (float32_greater)
        assert t.layout == RM and dim == -1 and keepdim and t.dtype == ttnn.float32
        log.append("argmax")
        return MeshTensor(t.data.argmax(dim=-1, keepdim=True), RM, ttnn.uint32)

    def to_layout(t, layout, memory_config=None):
        log.append(f"to_layout {'TILE' if layout == TILE else 'RM'}")
        return MeshTensor(t.data.clone(), layout, t.dtype)

    def typecast(t, dtype):
        assert t.layout == TILE
        log.append("typecast")
        if dtype == ttnn.float32:
            return MeshTensor(t.data.float(), TILE, dtype)
        assert dtype == ttnn.uint32 and torch.equal(t.data, t.data.round()) and (t.data >= 0).all()
        return MeshTensor(t.data.to(torch.int64), TILE, dtype)

    def add(a, b, memory_config=None):
        assert a.layout == b.layout == TILE and a.dtype == b.dtype == ttnn.float32
        log.append("add")
        return MeshTensor(a.data + b.data, TILE, ttnn.float32)

    def gather(t, dim, index):
        assert t.layout == index.layout == RM and dim == -1 and index.dtype == ttnn.uint32
        log.append("gather")
        return MeshTensor(t.data.gather(-1, index.data), RM, t.dtype)

    def reshape(t, shape):
        return MeshTensor(t.data.reshape(*t.data.shape[:2], *shape), t.layout, t.dtype)

    def deallocate(t):
        t.freed = True

    for name, fn in dict(
        all_gather=all_gather,
        pad=pad,
        argmax=argmax,
        to_layout=to_layout,
        typecast=typecast,
        add=add,
        gather=gather,
        reshape=reshape,
        deallocate=deallocate,
    ).items():
        monkeypatch.setattr(ttnn, name, fn)
    return log


def _merge_on_fake_mesh(monkeypatch, idx, val, part):
    """_resolve_greedy_device on fake mesh tensors: candidates idx / val [rows, users, chips] -> (ids [rows, users] of
    chip 0 of each row, after checking the row agrees and the layout, the op log)."""
    rows, cols, _ = idx.shape
    log = _fake_mesh_ops(monkeypatch, tp_axis=1)
    starts = greedy_part_starts(cols, part)  # (GREEDY_GATHER_COLS as patched)
    m = SimpleNamespace(
        args=SimpleNamespace(tp_axis=1),
        cols=cols,
        _greedy_part_starts=MeshTensor(
            starts.expand(rows, cols, *starts.shape).clone(), ttnn.TILE_LAYOUT, ttnn.float32
        ),
    )

    def per_chip(x, dtype):  # chip (r, c): its candidates for row r's users, [1, 1, users, 1]
        return MeshTensor(x.permute(0, 2, 1).reshape(rows, cols, 1, 1, cols, 1).clone(), ttnn.ROW_MAJOR_LAYOUT, dtype)

    out = Qwen38FlashNextModel._resolve_greedy_device(m, per_chip(idx, ttnn.uint32), per_chip(val, ttnn.float32))
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT and out.dtype == ttnn.uint32
    assert out.data.shape == (rows, cols, 1, cols), "[1, users] on every chip"
    assert torch.equal(out.data, out.data[:, :1].expand_as(out.data)), "the chips of a row agree"
    assert not out.freed
    return out.data[:, 0, 0], log


def _ulps(x, n):
    """fp32 x moved n ulps up (n > 0) or down (n < 0)."""
    x = torch.as_tensor(x, dtype=torch.float32)
    for _ in range(abs(n)):
        x = torch.nextafter(x, torch.tensor(float("inf") if n > 0 else float("-inf")))
    return x


def _near_ties(part, rows=8, cols=ROW_CHIPS):
    """Candidates [rows, users, chips] (idx, val) of one-ulp near ties across 2, 3 and 4 chips, positive and negative
    maxima, the winner on a higher or a lower chip, ids at the edges of the chips' parts; the others far below."""
    idx = torch.zeros(rows, cols, cols, dtype=torch.long)
    val = torch.full((rows, cols, cols), -1000.0)
    cases = []
    for top in (30.0, -70.0, 1.0e-3, -2.5):
        cases += [
            {0: _ulps(top, 0), 3: _ulps(top, 1)},  # 2 chips, the higher chip one ulp above
            {1: _ulps(top, 1), 2: _ulps(top, 0)},  # 2 chips, the lower chip one ulp above
            {1: _ulps(top, 0), 2: _ulps(top, 2), 3: _ulps(top, 1)},  # 3 chips
            {0: _ulps(top, 2), 1: _ulps(top, 0), 2: _ulps(top, 3), 3: _ulps(top, 1)},  # 4 chips
            {0: _ulps(top, -1), 1: _ulps(top, 0)},  # one ulp below on chip 0
            {2: _ulps(top, 0), 3: _ulps(top, 0)},  # an exact tie: the lower chip
            {0: _ulps(top, 0), 1: _ulps(top, 1), 2: _ulps(top, 1)},  # a tie at the top behind a near tie
            {3: _ulps(top, 1), 0: _ulps(top, 0)},
        ]
    g = torch.Generator().manual_seed(11)
    edges = torch.tensor([0, 1, part - 2, part - 1])
    for n, case in enumerate(cases[: rows * cols]):
        r, u = divmod(n, cols)
        for c, v in case.items():
            val[r, u, c] = v
            idx[r, u, c] = edges[int(torch.randint(0, len(edges), (1,), generator=g))]
    return idx, val


@pytest.mark.parametrize("seed", range(5))
def test_the_device_merge_ops_give_the_host_merges_ids(monkeypatch, seed):
    """_resolve_greedy_device on fake mesh tensors (8 x 4 mesh, the real vocabulary): the chips' candidates of
    _greedy_device ([1, 1, users, 1] index uint32 / value fp32, ROW_MAJOR) -> the same ids on every chip of a row,
    [1, users] uint32 ROW_MAJOR, equal to greedy_merge_host and its emulation; ties planted across chips."""
    rows, cols, part = 8, ROW_CHIPS, REAL_VOCAB // ROW_CHIPS
    g = torch.Generator().manual_seed(seed)
    # [rows, users, chips] candidates, with few distinct values: ties across chips.
    idx = torch.randint(0, part, (rows, cols, cols), generator=g)
    val = torch.randint(0, 3, (rows, cols, cols), generator=g).float()
    ids, log = _merge_on_fake_mesh(monkeypatch, idx, val, part)
    expected = greedy_merge_host(idx, val, part)
    assert torch.equal(ids, expected)
    assert torch.equal(greedy_merge_device_emulation(idx, val, part), expected)
    assert log == [
        "pad", "all_gather", "argmax", "pad", "all_gather", "to_layout TILE", "typecast", "add", "to_layout RM",
        "gather", "to_layout TILE", "typecast", "to_layout RM",
    ], "aligned pages: no composite all_gather"  # fmt: skip


def test_one_ulp_near_ties_across_chips_merge_exactly(monkeypatch):
    """Near ties one fp32 ulp apart on 2, 3 and 4 chips (the Galaxy failure of 2026-11-18), positive and negative: the
    padded, aligned all_gather keeps every bit, so the device merge picks what greedy_merge_host picks."""
    part = REAL_VOCAB // ROW_CHIPS
    idx, val = _near_ties(part)
    expected = greedy_merge_host(idx, val, part)
    ids, log = _merge_on_fake_mesh(monkeypatch, idx, val, part)
    assert "all_gather composite" not in log
    wrong = (ids != expected).nonzero().tolist()
    assert not wrong, f"device merge differs from the host merge at {wrong}"
    assert torch.equal(greedy_merge_device_emulation(idx, val, part), expected)


def test_the_unpadded_merge_loses_near_ties(monkeypatch):
    """The precision model reproduces the Galaxy failure: without the padding (1 column per chip: a 4 B page, the
    composite all_gather) the same near ties merge to the wrong chip. Guards the fake, not the model."""
    part = REAL_VOCAB // ROW_CHIPS
    monkeypatch.setattr(model_module, "GREEDY_GATHER_COLS", 1)
    idx, val = _near_ties(part)
    ids, log = _merge_on_fake_mesh(monkeypatch, idx, val, part)
    assert "all_gather composite" in log
    assert (ids != greedy_merge_host(idx, val, part)).any(), "the composite path should have lost a near tie"


# Increment 1b: the device merge, emulated.


def _chip_candidates(logits, chips):
    """Full logits [rows, users, vocab] -> what each chip's _greedy_device returns for its contiguous vocab part, per
    user: (index in the part: the first maximum, as ttnn.argmax; its fp32 value), each [rows, users, chips]."""
    rows, users, vocab = logits.shape
    parts = logits.reshape(rows, users, chips, vocab // chips)
    idx = parts.argmax(dim=-1)  # torch.argmax: the first index among equal maxima
    return idx, parts.gather(-1, idx[..., None])[..., 0]


def _check_merges(logits, chips=ROW_CHIPS):
    idx, val = _chip_candidates(logits, chips)
    part = logits.shape[-1] // chips
    expected = logits.argmax(dim=-1)
    host = greedy_merge_host(idx, val, part)
    device = greedy_merge_device_emulation(idx, val, part)
    assert torch.equal(host, expected), "today's host merge differs from torch.argmax"
    assert torch.equal(device, host), f"emulated device merge differs at {(device != host).nonzero().tolist()}"


def test_the_real_vocabulary_is_exact_in_fp32():
    assert REAL_VOCAB % (ROW_CHIPS * ttnn.TILE_SIZE) == 0 and REAL_VOCAB <= FP32_EXACT_INTEGERS
    top = torch.tensor([REAL_VOCAB - 1], dtype=torch.float32)
    assert int(top) == REAL_VOCAB - 1


@pytest.mark.parametrize("seed", range(20))
def test_device_merge_emulation_equals_host_greedy_on_random_logits(seed):
    g = torch.Generator().manual_seed(seed)
    _check_merges(torch.randn(8, 4, 4 * 256, generator=g))
    # Few distinct values: ties inside parts and across chips everywhere.
    _check_merges(torch.randint(0, 4, (8, 4, 4 * 64), generator=g).float())


def test_device_merge_emulation_on_the_real_vocabulary_with_planted_ties():
    g = torch.Generator().manual_seed(7)
    rows, users, part = 2, 4, REAL_VOCAB // ROW_CHIPS
    logits = torch.randn(rows, users, REAL_VOCAB, generator=g)
    top = 100.0
    logits[0, 0, [5, 70_000]] = top  # within chip 0 and on chip 1: chip 0's id
    logits[0, 1, [part - 1, part]] = top  # across the boundary of parts 0 / 1: the last id of part 0
    logits[0, 2, [3 * part + 9, 2 * part + 9, part + 9]] = top  # three chips at the same offset: chip 1's
    logits[0, 3, REAL_VOCAB - 1] = top  # the very last id, alone
    logits[1, 0, [10, 11, 12]] = top  # three ties in one part: the first
    logits[1, 1, [2 * part - 1, 3 * part]] = top  # the last of part 1, the first of part 3
    logits[1, 2, part + 1] = top
    logits[1, 2, part + 2] = torch.nextafter(torch.tensor(top), torch.tensor(0.0))  # a near tie below: no tie
    logits[1, 3, :] = -1.0  # a flat row: id 0
    _check_merges(logits)
    # One-ulp near ties across chips (positive and negative maxima, on the parts' edges).
    near = torch.randn(rows, users, REAL_VOCAB, generator=g) - 200.0
    near[0, 0, [part - 1, part]] = torch.stack([_ulps(30.0, 0), _ulps(30.0, 1)])  # the boundary: chip 1's
    near[0, 1, [9, 3 * part + 9]] = torch.stack([_ulps(30.0, 1), _ulps(30.0, 2)])
    near[0, 2, [part + 5, 2 * part + 5, 3 * part + 5]] = torch.stack(
        [_ulps(-70.0, 0), _ulps(-70.0, 2), _ulps(-70.0, 1)]
    )
    near[0, 3, [c * part + 4 for c in range(4)]] = torch.stack([_ulps(2.5, n) for n in (2, 0, 3, 1)])
    near[1, 0, [7, 2 * part]] = torch.stack([_ulps(-1.0, 1), _ulps(-1.0, 0)])  # the lower chip one ulp above
    near[1, 1, [REAL_VOCAB - 1, 0]] = torch.stack([_ulps(5.0, 1), _ulps(5.0, 0)])  # the very last id wins
    _check_merges(near)


@pytest.mark.parametrize("padded", [16, 1024])
def test_device_merge_emulation_with_padded_vocabulary_columns(padded):
    """Padding columns at the end of the vocabulary (the last chip's part), masked with -inf, or tying with the real
    maximum, or holding it: the merge picks what torch.argmax picks in each case."""
    g = torch.Generator().manual_seed(padded)
    vocab = 4 * 2048
    logits = torch.randn(4, 4, vocab, generator=g)
    logits[0, :, vocab - padded :] = float("-inf")  # masked padding
    logits[1, :, vocab - padded :] = logits[1].amax(dim=-1, keepdim=True)  # padding equal to the max: lowest id wins
    logits[2, :, vocab - padded :] = 50.0  # padding above everything: its first column
    logits[3, :, :] = float("-inf")  # every real column masked as well: all ties, id 0
    _check_merges(logits)


# Buffer lifecycle of a decode step's unpacking (Galaxy 2026-11-18: with the feedback on, the token pack is one n-gram
# field, ttnn.slice of the whole pack returned the pack itself, the warm-up step freed it as its own temporary, and the
# capture that followed read a freed buffer: "Input Tensor is not allocated").


class Buffer:
    def __init__(self):
        self.freed = False


class LiveTensor:
    """A fake device tensor whose buffer may be shared (views) and freed; any op on a freed buffer raises."""

    def __init__(self, shape, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32, buffer=None):
        self.shape, self.layout, self.dtype = tuple(shape), layout, dtype
        self.buffer = buffer or Buffer()

    def buffer_address(self):
        return id(self.buffer)


def _alive(*tensors):
    for t in tensors:
        if isinstance(t, LiveTensor) and t.buffer.freed:
            raise RuntimeError("TT_FATAL: Input Tensor is not allocated")


@pytest.fixture
def live_ops(monkeypatch):
    """ttnn ops on LiveTensor as ttnn behaves: ttnn.slice of the whole tensor and to_layout to its own layout return
    the input itself (slice.cpp no-op check), reshape and bitcast are views (same buffer), the rest allocate."""

    def new(shape, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32):
        return LiveTensor(shape, layout, dtype)

    def tslice(t, begins, ends):
        _alive(t)
        if all(b == 0 for b in begins) and tuple(ends) == t.shape:
            return t
        return new([e - b for b, e in zip(begins, ends)], t.layout, t.dtype)

    def to_layout(t, layout, **kw):
        _alive(t)
        return t if layout == t.layout else new(t.shape, layout, t.dtype)

    def reshape(t, shape):
        _alive(t)
        return LiveTensor(shape, t.layout, t.dtype, buffer=t.buffer)

    def bitcast(t, dtype):
        _alive(t)
        return LiveTensor(t.shape, t.layout, dtype, buffer=t.buffer)

    def embedding(ids, table, **kw):
        _alive(ids, table)
        return new((1, 1, ids.shape[-1], table.shape[-1]), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16)

    def typecast(t, dtype):
        _alive(t)
        return new(t.shape, t.layout, dtype)

    def rsub(t, value):
        _alive(t)
        return new(t.shape, t.layout, t.dtype)

    def all_gather(t, dim, cluster_axis=None, **kw):  # the row's chips' copies side by side: a new tensor
        _alive(t)
        shape = list(t.shape)
        shape[dim] *= 4
        return new(tuple(shape), t.layout, t.dtype)

    def deallocate(t):
        t.buffer.freed = True

    for name, fn in dict(
        slice=tslice,
        to_layout=to_layout,
        reshape=reshape,
        bitcast=bitcast,
        embedding=embedding,
        typecast=typecast,
        rsub=rsub,
        all_gather=all_gather,
        deallocate=deallocate,
    ).items():
        monkeypatch.setattr(ttnn, name, fn)


class UnpackModel(TokenModel):
    """What Qwen38FlashNextModel._unpack_decode reads: the position pack (no QSA indexer), the token pack (one PLE
    layer), the RoPE table."""

    decode_pack = Qwen38FlashNextModel.decode_pack
    _unpack_decode = Qwen38FlashNextModel._unpack_decode

    def __init__(self, feedback):
        super().__init__(feedback)
        self._decode_pack = None
        self.args = SimpleNamespace(rope_tables=SimpleNamespace(dim=8), tp_axis=1)
        self._rope_table = LiveTensor((1, 1, 64, 16), dtype=ttnn.bfloat16)

    def _indexer(self):
        return None


@pytest.mark.parametrize("feedback", [True, False], ids=["feedback", "packed_ids"])
def test_a_steps_unpacking_never_frees_the_persistent_inputs(live_ops, feedback):
    """The warm-up step and the capture run the same unpacking on the same persistent inputs, the warm-up's temporaries
    freed in between (decode_slots_device): every persistent input stays allocated, whatever the packs' layout (with
    the feedback the token pack is one field spanning the whole tensor)."""
    model = UnpackModel(feedback)
    model.layers[0].ngram.cfg.embed_dim = 32  # the chip's own user's 32 values: a field as wide as its aligned pack
    inputs = SlotDecodeInputs()
    inputs.width = NARROW
    inputs.tensors["packed"] = LiveTensor((1, 1, 1, model.decode_pack().width))
    inputs.tensors["token_packed"] = LiveTensor((1, 1, 1, model.token_pack().width))
    inputs.token_ids.tensor = LiveTensor((1, model.cols))
    if feedback:
        pack = model.token_pack()
        assert pack.fields == {f"ngram.{PLE_LAYER}": (0, pack.width)}, "one field: the whole token pack"
    for step in ("warm-up", "capture"):
        owned = []
        model._unpack_decode(inputs, owned)  # raises on a freed input
        for t in owned:
            ttnn.deallocate(t)  # as decode_slots_device after the step
        persistent = [inputs.packed, inputs.token_packed, inputs.token_ids.tensor, model._rope_table]
        assert not any(t.buffer.freed for t in persistent), f"{step}: a persistent input was freed"


def test_the_ngram_field_is_the_chips_own_user_and_the_row_gather_restores_the_row():
    """token_fields' n-gram field holds chip (r, c)'s own user's embedding (token_pack_of: E values per chip, a quarter
    of the row's); the step's all_gather along the row (column order, _unpack_decode) gives back the row's users
    user-major, the field every chip got from the host before 2026-11-27."""
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel, token_pack_of

    rows, cols, E = 2, 4, 8
    emb = torch.randn(rows, cols, E).to(torch.bfloat16)
    layer = SimpleNamespace(layer_idx=1, ngram=SimpleNamespace(cfg=SimpleNamespace(embed_dim=E), dtype=None))
    model = SimpleNamespace(rows=rows, cols=cols, device_token_feedback=True, _ple_layers=lambda: [layer])
    fields = Qwen38FlashNextModel.token_fields(model, torch.zeros(rows, cols, dtype=torch.long), None, ngram={1: emb})
    field = fields["ngram.1"]
    assert field.shape == (rows, cols, E) and torch.equal(field, emb.float())
    assert token_pack_of(model, with_ids=False).fields["ngram.1"] == (0, E)
    gathered = torch.cat([field[:, c] for c in range(cols)], dim=-1)  # the row's chips in column order
    assert torch.equal(gathered, emb.float().reshape(rows, cols * E)), "the row's users, user-major"

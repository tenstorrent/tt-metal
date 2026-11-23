# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/slot_trace.py SlotDecodeTrace.decode on the host: the position inputs of the next step are written while the
device runs this one (after the replay is launched, before its logits are read), into the trace of the next step's QSA
width, and used only when the next step has exactly the predicted width, positions and users; otherwise they are
written again on the critical path."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.test_decode_pack import _indexer as qsa_indexer
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs, SlotTable

NARROW, WIDE = 64, 128


class FakeModel:
    """The parts of Qwen38FlashNextModel a traced decode uses; every call is logged in order."""

    def __init__(self, log, max_seq_len=1024):
        self.rows, self.cols = 2, 2
        self.slots = SlotTable(self.rows, self.cols)
        self.args = SimpleNamespace(max_seq_len=max_seq_len)
        self.mesh = None
        self.layers = []
        self.log = log
        self.fail_ahead = False  # the write-ahead (positions given) raises
        self.device_token_feedback = False  # the token inputs are a stub here (tests/test_device_token_feedback.py)
        self.slots_pending = False  # a verify step left GDN prefix slots unsettled

    def settle_gdn_slots(self):
        if self.slots_pending:
            self.log.append(("settle",))
            self.slots_pending = False

    def _indexer(self):
        return None

    def decode_width(self, active, positions=None):
        at = self.slots.position if positions is None else positions
        return WIDE if int(torch.where(active, at, 0).max()) >= 100 else NARROW

    def decode_position_inputs(self, active, inputs=None, width=None, positions=None):
        if positions is not None and self.fail_ahead:
            raise RuntimeError("write failed")
        at = self.slots.position if positions is None else positions
        self.log.append(("positions", width, at.clone().tolist(), active.clone().tolist()))
        inputs.positions, inputs.active, inputs.width = at.clone(), active.clone(), width
        inputs.writes += 1  # one packed write
        return inputs

    def decode_token_inputs(self, tokens, active, inputs):
        self.log.append(("tokens",))
        inputs.writes += 1  # one packed write
        return inputs

    def decode_logits_read(self, logits):
        return logits

    def _logits_compose(self, logits):
        return self._logits_host(logits)

    def _logits_host(self, logits):
        self.log.append(("read", logits))
        return torch.zeros(self.rows, self.cols, 8)


@pytest.fixture
def traced(monkeypatch):
    log = []
    monkeypatch.setattr(ttnn, "execute_trace", lambda mesh, trace_id, cq_id, blocking: log.append(("replay", trace_id)))
    monkeypatch.setattr(ttnn, "record_event", lambda mesh, cq_id: "replayed")
    monkeypatch.setattr(ttnn, "event_synchronize", lambda event: None)
    model = FakeModel(log)
    model.slots.start(range(4))
    trace = SlotDecodeTrace(model)
    trace.traces = {w: (w, SlotDecodeInputs(), (f"logits {w}", None, None, f"logits {w}")) for w in (NARROW, WIDE)}
    return trace, model, log


def _step(trace, model, active):
    model.log.clear()
    trace.decode(torch.zeros(model.rows, model.cols, dtype=torch.long), active)
    return list(model.log)


def test_steady_decode_writes_each_steps_positions_ahead_once(traced):
    trace, model, log = traced
    model.slots.position[:] = torch.tensor([[5, 9], [0, 2]])
    active = torch.ones(2, 2, dtype=torch.bool)
    first = _step(trace, model, active)
    # No step was written ahead yet: this step's positions on the critical path, then the next step's after the replay.
    assert [e[0] for e in first] == ["positions", "tokens", "replay", "positions", "read"]
    assert first[0][2] == [[5, 9], [0, 2]] and first[3][2] == [[6, 10], [1, 3]]
    for _ in range(3):
        later = _step(trace, model, active)
        assert [e[0] for e in later] == ["tokens", "replay", "positions", "read"], later
    assert model.slots.position.tolist() == [[9, 13], [4, 6]]
    summary = trace.split_summary()
    assert summary["steps"] == 4 and summary["ahead_hit_rate"] == 0.75
    phases = {"position_inputs_ms", "token_inputs_ms", "launch_ms", "write_ahead_ms", "replay_ms", "wait_replay_ms"}
    assert set(summary) >= phases | {"read_back_ms", "logits_host_ms", "step_ms"}
    assert summary["writes"] == 1 and summary["ahead_writes"] == 1, "steady: one write before the replay, one ahead"
    assert [t["writes"] for t in trace.step_times] == [2, 1, 1, 1], "the first step also writes its positions"


def test_changed_users_or_positions_write_the_positions_again(traced):
    trace, model, _ = traced
    active = torch.ones(2, 2, dtype=torch.bool)
    _step(trace, model, active)
    paused = active.clone()
    paused[0, 1] = False  # a user pauses: the step written ahead assumed it would take part
    events = _step(trace, model, paused)
    assert events[0][0] == "positions" and events[0][3] == paused.tolist()
    model.slots.start([3])  # a new user prefilled in slot 3 between two steps: its position moved
    model.slots.position[1, 1] = 40
    events = _step(trace, model, paused)
    assert events[0][0] == "positions" and events[0][2][1][1] == 40
    assert _step(trace, model, paused)[0][0] == "tokens", "the same users again: written ahead"
    model.slots.position[0, 1] = 7  # the paused slot's position moves (a prefill): not an input of the step
    assert _step(trace, model, paused)[0][0] == "tokens", "an idle slot's position does not enter the inputs"


def test_the_next_steps_positions_go_to_its_widths_trace(traced):
    trace, model, _ = traced
    model.slots.position[:] = torch.tensor([[98, 0], [0, 0]])
    active = torch.ones(2, 2, dtype=torch.bool)
    events = _step(trace, model, active)  # at 98: narrow; the next step (99) is narrow too
    assert events[2] == ("replay", NARROW) and events[3][1] == NARROW
    events = _step(trace, model, active)  # at 99: narrow; the next one (100) is wide, written into the wide trace
    assert events[0][0] == "tokens" and events[1] == ("replay", NARROW) and events[2][1] == WIDE
    events = _step(trace, model, active)
    assert events[0][0] == "tokens" and events[1] == ("replay", WIDE), "the wide step was written ahead"


def test_nothing_is_written_ahead_past_max_seq_len_or_after_release(traced):
    trace, model, _ = traced
    model.args.max_seq_len = 8
    model.slots.position[:] = 6
    active = torch.ones(2, 2, dtype=torch.bool)
    events = _step(trace, model, active)  # at 6: the next step (7) is the last position
    assert [e[0] for e in events] == ["positions", "tokens", "replay", "positions", "read"]
    events = _step(trace, model, active)  # at 7: no step after it
    assert [e[0] for e in events] == ["tokens", "replay", "read"]
    model.slots.position[:] = 3
    _step(trace, model, active)
    assert trace._ahead is not None
    trace.traces = {}  # (release() frees the traces, whose inputs hold what was written ahead)
    trace.release()
    assert trace._ahead is None


def test_a_failed_write_ahead_still_completes_the_step(traced):
    trace, model, _ = traced
    active = torch.ones(2, 2, dtype=torch.bool)
    _step(trace, model, active)
    model.fail_ahead = True
    before = model.slots.position.clone()
    events = _step(trace, model, active)  # used what was written ahead, then the next write fails
    assert [e[0] for e in events] == ["tokens", "replay", "read"]
    assert torch.equal(model.slots.position, before + 1), "the step advanced the positions"
    assert trace._ahead is None
    model.fail_ahead = False
    events = _step(trace, model, active)
    assert events[0][0] == "positions", "nothing written ahead: written on the critical path"


class FieldsModel:
    """What Qwen38FlashNextModel.decode_fields reads: the slot table, the QSA indexer, the RoPE table's rows."""

    decode_fields = Qwen38FlashNextModel.decode_fields

    def __init__(self, rows=4, cols=4, rope_offset=0):
        self.rows, self.cols = rows, cols
        self.slots = SlotTable(rows, cols)
        self.indexer = qsa_indexer(budget=128, ratio=4, rope_offset=rope_offset)
        self._rope_table = SimpleNamespace(shape=(1, 1, 8192, 128))

    def _indexer(self):
        return self.indexer


def _same_fields(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_the_key_covers_every_input_written_ahead():
    """decode_fields (the inputs written ahead) depends only on what SlotDecodeTrace._key holds: the positions of the
    users that take the step, which users those are and the RoPE offset. Not on the users themselves (a slot freed
    and given to a new user at the same position), nor on the slots that wait or are empty."""
    g = torch.Generator().manual_seed(3)
    for _ in range(50):
        model = FieldsModel()
        model.slots.start(range(16))
        positions = torch.randint(0, 2000, (4, 4), generator=g)
        active = torch.rand(4, 4, generator=g) < 0.7
        want = model.decode_fields(positions, active)
        # The slots that wait: other positions, released, or given to a new user.
        other = torch.where(active, positions, torch.randint(0, 2000, (4, 4), generator=g))
        for slot in range(16):
            if not active[divmod(slot, 4)]:
                model.slots.free(slot)
        assert _same_fields(model.decode_fields(other, active), want), "a waiting slot changed the inputs"
        # An active slot released and given to a new user that reached the same position.
        if active.any():
            slot = int(active.flatten().nonzero()[0])
            model.slots.free(slot)
            model.slots.start([slot])
            assert _same_fields(model.decode_fields(positions, active), want), "a reused slot changed the inputs"
        # What the key holds does change them.
        moved = positions + active.long()
        if active.any():
            assert not _same_fields(model.decode_fields(moved, active), want)
        shifted = FieldsModel(rope_offset=256)
        shifted.slots.start(range(16))
        assert not active.any() or not _same_fields(shifted.decode_fields(positions, active), want)


def test_a_slot_released_and_reused_between_two_steps(traced):
    trace, model, _ = traced
    active = torch.ones(2, 2, dtype=torch.bool)
    model.slots.position[:] = torch.tensor([[50, 60], [70, 80]])
    _step(trace, model, active)  # writes ahead for 51, 61, 71, 81 with every user
    model.slots.free(1)  # the user of slot 1 finishes
    rest = active.clone()
    rest[0, 1] = False
    events = _step(trace, model, rest)
    assert events[0][0] == "positions", "one user fewer: written again"
    # A new user in slot 1, prefilled to exactly the position the step written ahead assumed for it.
    model.slots.start([1])
    model.slots.position[0, 1] = 62
    events = _step(trace, model, rest)
    assert events[0][0] == "tokens", "the waiting new user does not enter the inputs"
    events = _step(trace, model, active)
    assert events[0][0] == "positions", "the new user joins: written again"
    predicted = int(model.slots.position[0, 1])  # what the step before wrote ahead for slot 1
    model.slots.free(1)
    model.slots.start([1])
    model.slots.position[0, 1] = predicted  # reused again, the new user prefilled to that position
    events = _step(trace, model, active)
    assert events[0][0] == "tokens", "a reused slot at the predicted position: the same inputs (key hit)"


def test_a_pending_verify_selection_is_settled_before_the_replay(traced):
    """review2 finding 3: a replay runs no Python, so the traced plain step settles the GDN prefix slots a verify step
    left pending before it writes its inputs and replays (nothing when settled, as in the tests above)."""
    trace, model, _ = traced
    active = torch.ones(2, 2, dtype=torch.bool)
    _step(trace, model, active)
    model.slots_pending = True
    step = _step(trace, model, active)
    assert [e[0] for e in step] == ["settle", "tokens", "replay", "positions", "read"], step
    assert [e[0] for e in _step(trace, model, active)] == ["tokens", "replay", "positions", "read"]

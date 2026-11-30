# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-142: a traced speculative step with the accept on device enqueues its accept trace and MTP draft chain before
the host reads the picks and drafts, and reads them on a second command queue (slots.READ_CQ) behind an event recorded
after the MTP replay. Host tests, no device: the order of replays, events, waits and reads a step issues, the fallbacks
(no second queue, a step policy, a chain width not captured yet), the queue probe and the entry points' queue count.

The device side (the read on the second queue while DECODE_CQ runs the accept and the chain; outputs identical to the
read-first order) is the Galaxy runbook's (test_galaxy_speculative / bench_spec with QWEN38_SPEC_ACCEPT_ON_DEVICE=1).
"""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt import slots, spec_trace
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.slots import DECODE_CQ, READ_CQ
from models.demos.qwen38_flash_next.tt.spec_trace import SlotVerifyTrace

ROWS, COLS = 2, 4
WIDTH = 512


def _fake_ttnn(monkeypatch, log):
    monkeypatch.setattr(
        spec_trace.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid, cq_id))
    )

    def record_event(mesh, cq):
        log.append(("event", cq))
        return ("event", cq)

    monkeypatch.setattr(spec_trace.ttnn, "record_event", record_event)
    monkeypatch.setattr(spec_trace.ttnn, "event_synchronize", lambda event: log.append(("host wait", event[1])))
    monkeypatch.setattr(
        spec_trace.ttnn, "wait_for_event", lambda cq, event: log.append(("queue wait", cq, "for", event[1]))
    )


def _trace(monkeypatch, log, k=3, read_cq=READ_CQ, defer_chain=True, chain_widths=(WIDTH,)):
    """A SlotVerifyTrace of one QSA width with device picks, the MTP head, the accept on device and (k >= 2) a chain;
    chain_widths: the widths whose chain traces exist (the chain's depths run at WIDTH)."""
    _fake_ttnn(monkeypatch, log)
    picks = torch.randint(0, 50, (ROWS, COLS, k + 1), generator=torch.Generator().manual_seed(k))
    drafts = picks + 1

    def read(ids, cq_id=None):
        log.append(("read", ids, cq_id))
        return picks, drafts

    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        mesh=None,
        args=SimpleNamespace(max_seq_len=4096),
        slots=SimpleNamespace(position=torch.zeros(ROWS, COLS, dtype=torch.long), live=torch.ones(ROWS, COLS).bool()),
        decode_width=lambda active, positions: WIDTH,
        verify_inputs=lambda tokens, active, inputs, width, **kw: log.append(("inputs",)) or [],
        verify_picks_and_drafts_from_ids=read,
        settle_mtp_block_sum=lambda: log.append(("settle",)),
    )
    model.verify_input_activity = Qwen38FlashNextModel.verify_input_activity.__get__(model)
    model.check_verify_positions = Qwen38FlashNextModel.check_verify_positions.__get__(model)
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k, trace.mtp = model, k, True
    trace.picks_on_device, trace.accept_on_device, trace.defer_chain, trace.read_cq = True, True, defer_chain, read_cq
    trace._pending, trace.replays, trace.step_times, trace.drafts = None, {}, deque(), None
    trace._chain_pending = None
    trace.chain_prologue, trace.chain_prologue_trace = (
        False,
        None,
    )  # no chain prologue: these tests cover the order around the read
    trace.chain = (
        SimpleNamespace(
            save_block_sum=lambda: log.append(("save",)), restore_block_sum=lambda: log.append(("restore",))
        )
        if k >= 2
        else None
    )
    trace.chain_token_ids = SimpleNamespace(replayed=lambda: None)
    trace.capture_all = lambda: pytest.fail("a capture behind replays in flight")
    trace.traces = {
        WIDTH: {
            "inputs": None,
            "verify": "verify",
            "mtp": "mtp",
            "accept": "accept",
            "outputs": ("idx", "val", "picks ids"),
            "mtp_outputs": ("midx", "mval", "drafts ids", "both ids"),
        }
    }
    for w in chain_widths:
        trace.traces.setdefault(w, dict(trace.traces[WIDTH]))["chain"] = f"chain@{w}"
    return trace, picks, drafts


def _verify(trace, k):
    tokens = torch.zeros(ROWS, COLS, k + 1, dtype=torch.long)
    limits = torch.full((ROWS, COLS), 100, dtype=torch.long)
    return trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), limits=limits)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_the_accept_and_chain_go_ahead_of_the_read(monkeypatch, k):
    """With a second queue: verify, MTP, an event, the accept and every chain depth on DECODE_CQ, then READ_CQ waits
    for the event (not for the chain) and the picks and drafts are read there; the host never waits on DECODE_CQ."""
    log = []
    trace, picks, drafts = _trace(monkeypatch, log, k=k)
    got = _verify(trace, k)
    assert torch.equal(got, picks) and torch.equal(trace.drafts, drafts)
    chain = [("settle",), ("save",), *[("replay", f"chain@{WIDTH}", DECODE_CQ)] * (k - 1), ("restore",)]
    assert log == [
        ("inputs",),
        ("replay", "verify", DECODE_CQ),
        ("replay", "mtp", DECODE_CQ),
        ("event", DECODE_CQ),
        ("replay", "accept", DECODE_CQ),
        *(chain if k >= 2 else []),
        ("queue wait", READ_CQ, "for", DECODE_CQ),
        ("read", "both ids", READ_CQ),
    ]
    assert trace._accepted and trace.step_times[-1]["accept_ahead"] == 1.0
    assert (trace._chain_pending is not None) == (k >= 2)  # chain_drafts collects it after the host's accept


@pytest.mark.parametrize("read_cq", [READ_CQ, None])
def test_the_chain_plan_is_computed_once_per_step(monkeypatch, read_cq):
    """The ahead check and the chain enqueue share one _chain_plan (it calls decode_width per depth on host tensors)."""
    log = []
    trace, _, _ = _trace(monkeypatch, log, k=3, read_cq=read_cq)
    plans = []
    plan = trace._chain_plan
    trace._chain_plan = lambda start, active: plans.append(1) or plan(start, active)
    _verify(trace, 3)
    assert plans == [1]


def test_the_chain_timers_split_the_enqueue_from_the_time_it_runs_ahead(monkeypatch):
    """chain_enqueue_ms is the host's enqueue only; the time after it (the picks wait and the host's accept, while the
    chain already runs) goes to chain_ahead_ms, not into the enqueue (verify_ms holds the picks wait already)."""
    log = []
    trace, _, _ = _trace(monkeypatch, log, k=3)
    clock = iter([10.0, 10.002, 10.050, 10.051])  # enqueue start, enqueue end, collect start, after the ahead build
    monkeypatch.setattr(spec_trace.time, "perf_counter", lambda: next(clock, 10.060))
    trace.step_times.append({})
    trace._chain_pending = None
    trace._ahead = None
    trace._enqueue_chain([(2, WIDTH), (3, WIDTH)])
    trace.model.chain_drafts_host = lambda n: [torch.zeros(ROWS, COLS, dtype=torch.long)] * n
    trace._collect_chain(torch.zeros(ROWS, COLS), torch.ones(ROWS, COLS, dtype=torch.bool), torch.full((ROWS, COLS), 9))
    times = trace.step_times[-1]
    assert times["chain_enqueue_ms"] == pytest.approx(2.0)
    assert times["chain_ahead_ms"] == pytest.approx(48.0)
    assert times["chain_wait_read_ms"] == pytest.approx(9.0)


def test_without_a_second_queue_the_read_comes_first(monkeypatch):
    """No READ_CQ on the mesh: a read on DECODE_CQ would wait for the chain, so the step reads first, as before."""
    log = []
    trace, _, _ = _trace(monkeypatch, log, read_cq=None)
    _verify(trace, 3)
    names = [e[:2] for e in log]
    assert names.index(("read", "both ids")) < names.index(("replay", "accept"))
    assert ("host wait", DECODE_CQ) in log and not any(e[0] == "queue wait" for e in log)
    assert ("read", "both ids", None) in log  # on the default queue
    assert trace._accepted and trace.step_times[-1]["accept_ahead"] == 0.0


def test_a_step_policy_accepts_on_the_host_after_the_read(monkeypatch):
    """defer_chain off (a step policy picks the next width after the accept): no accept trace, the read as before."""
    log = []
    trace, _, _ = _trace(monkeypatch, log, defer_chain=False)
    _verify(trace, 3)
    assert not any(e[:2] == ("replay", "accept") for e in log)
    assert log[-2:] == [("host wait", DECODE_CQ), ("read", "both ids", None)]
    assert not trace._accepted and trace._chain_pending is None


def test_a_chain_width_not_captured_keeps_the_read_first(monkeypatch):
    """A chain depth whose width has no trace yet would capture behind replays in flight: the step falls back to the
    read-first order (whose _enqueue_chain captures with the verify and MTP replays done)."""
    log = []
    trace, _, _ = _trace(monkeypatch, log, chain_widths=())
    wider = 2 * WIDTH  # the chain's depths (positions k + 1 ..) cross into a width not captured yet
    trace.model.decode_width = lambda active, positions: WIDTH if int(positions.max()) <= trace.k else wider
    start, active = torch.zeros(ROWS, COLS, dtype=torch.long), torch.ones(ROWS, COLS, dtype=torch.bool)
    assert not trace._chain_traced(trace._chain_plan(start, active))
    captured = []
    trace.capture_all = lambda: captured.append(1) or trace.traces.setdefault(wider, {"chain": f"chain@{wider}"})
    _verify(trace, 3)
    names = [e[:2] for e in log]
    assert names.index(("read", "both ids")) < names.index(("replay", "accept"))
    assert captured == [1] and trace.step_times[-1]["accept_ahead"] == 0.0


def test_chain_plan_takes_each_depths_furthest_position():
    """Depth d of a step from p runs at p + k + 1 + d - 2 at most (every draft kept), clamped to the last position."""
    seen = []
    model = SimpleNamespace(
        args=SimpleNamespace(max_seq_len=100),
        decode_width=lambda active, positions: seen.append(positions.clone()) or int(positions.max()),
    )
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k = model, 3
    start = torch.tensor([[10, 95]])
    active = torch.tensor([[True, True]])
    plan = trace._chain_plan(start, active)
    assert [d for d, _ in plan] == [2, 3]
    assert [p.tolist() for p in seen] == [[[14, 99]], [[15, 99]]]  # 10 + 3 + 1 + d - 2; 95 + ... clamped to 99


def test_the_queue_probe(monkeypatch):
    """has_command_queue: an event on the queue (waited for), False when the mesh lacks it (the event raises)."""
    log = []

    def record_event(mesh, cq):
        if cq >= 1:
            raise RuntimeError(f"cq_id {cq} is out of range")
        return ("event", cq)

    monkeypatch.setattr(slots.ttnn, "record_event", record_event)
    monkeypatch.setattr(slots.ttnn, "event_synchronize", lambda event: log.append(event))
    assert slots.has_command_queue(None, 0) and log == [("event", 0)]
    assert not slots.has_command_queue(None, READ_CQ)


def test_the_queue_probe_propagates_other_device_errors(monkeypatch, expect_error):
    """Only the missing-queue error means "no queue": a device or dispatch failure during the probe is raised."""

    def record_event(mesh, cq):
        raise RuntimeError("TT_FATAL: device timeout waiting for completion queue")

    monkeypatch.setattr(slots.ttnn, "record_event", record_event)
    with expect_error(RuntimeError, "device timeout"):
        slots.has_command_queue(None, READ_CQ)


@pytest.mark.parametrize(
    "env, queues",
    [
        ({}, 2),  # both on by default
        ({"QWEN38_SPEC_ACCEPT_ON_DEVICE": "1"}, 2),
        ({"QWEN38_SPEC_ACCEPT_ON_DEVICE": "1", rc.SPEC_READ_CQ_ENV: "0"}, 1),
        ({"QWEN38_SPEC_ACCEPT_ON_DEVICE": "0"}, 1),
        ({"QWEN38_SPEC_ACCEPT_ON_DEVICE": "0", rc.SPEC_READ_CQ_ENV: "1"}, 1),
    ],
)
def test_entry_points_open_a_second_queue_only_when_a_step_reads_on_it(env, queues):
    assert rc.command_queues(environ=env) == queues


def test_the_read_queue_switch_is_on_by_default():
    assert rc.RunConfig.from_env({}).spec_read_cq
    assert not rc.RunConfig.from_env({rc.SPEC_READ_CQ_ENV: "0"}).spec_read_cq
    assert rc.SPEC_READ_CQ_ENV in rc.SWITCH_ENVS
    assert rc.SPEC_ACCEPT_ON_DEVICE_ENV == "QWEN38_SPEC_ACCEPT_ON_DEVICE"


@pytest.mark.parametrize("cq_id", [None, READ_CQ])
def test_the_row_reads_go_to_the_given_queue(monkeypatch, cq_id):
    """_row_chips_host reads one chip per mesh row on cq_id (no keyword for the default queue)."""
    calls = []
    monkeypatch.setattr(model_module.ttnn, "get_device_tensors", lambda t: [torch.full((1, 3), i) for i in range(8)])
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda chip, **kw: calls.append(kw) or chip)
    model = SimpleNamespace(rows=2, cols=4, row_reads_one_chip=True)
    out = Qwen38FlashNextModel._row_chips_host(model, "t", cq_id)
    assert out[:, 0, 0].tolist() == [0, 4]  # column 0 of each row
    assert calls == [{} if cq_id is None else {"cq_id": cq_id}] * 2


@pytest.mark.parametrize("cq_id", [None, READ_CQ])
def test_the_mesh_row_read_is_one_read_on_the_given_queue(monkeypatch, cq_id):
    """row_read_mesh: _row_chips_host reads the whole mesh tensor once (ttnn.from_device on cq_id) and takes each mesh
    row's column-0 chip from that host copy: the same values as the per-row reads."""
    reads = []
    mesh_host = [torch.full((1, 3), i) for i in range(8)]
    monkeypatch.setattr(model_module.ttnn, "from_device", lambda t, **kw: reads.append((t, kw)) or "host")
    monkeypatch.setattr(model_module.ttnn, "get_device_tensors", lambda t: mesh_host if t == "host" else None)
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda chip, **kw: chip)
    model = SimpleNamespace(rows=2, cols=4, row_reads_one_chip=True, row_read_mesh=True)
    out = Qwen38FlashNextModel._row_chips_host(model, "t", cq_id)
    assert out[:, 0, 0].tolist() == [0, 4], "column 0 of each mesh row"
    assert reads == [("t", {} if cq_id is None else {"queue_id": cq_id})], "one read of the mesh tensor"


@pytest.mark.parametrize("read_cq", [READ_CQ, None], ids=["on READ_CQ", "on DECODE_CQ (one queue)"])
def test_a_plain_steps_greedy_read_waits_for_the_replay_only(monkeypatch, read_cq):
    """SlotDecodeTrace.decode(greedy) with a second queue: wait for the replay's event on READ_CQ and read the ids
    there (not behind the next step's position inputs written ahead on DECODE_CQ); with one queue: on DECODE_CQ."""
    from collections import deque

    from models.demos.qwen38_flash_next.tt import slot_trace

    log = []
    monkeypatch.setattr(slot_trace.ttnn, "wait_for_event", lambda cq, event: log.append(("wait on", cq, event)))
    outputs = SimpleNamespace(greedy=lambda cq_id=None: log.append(("read", cq_id)) or "ids")
    trace = slot_trace.SlotDecodeTrace.__new__(slot_trace.SlotDecodeTrace)
    trace.model, trace.step_times, trace.read_cq, trace._replayed = (
        SimpleNamespace(),
        deque([{"step_ms": 0.0}]),
        read_cq,
        "replay event",
    )
    trace.decode_outputs = lambda tokens, active: outputs
    assert trace.decode("tokens", "active", greedy=True) == "ids"
    if read_cq is None:
        assert log == [("read", None)]
    else:
        assert log == [("wait on", READ_CQ, "replay event"), ("read", READ_CQ)]
    assert "read_back_ms" in trace.step_times[-1]

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The record order, ownership and credits used by the GLM-5.4 visit runner."""

import gc
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice
from queue import Queue
from threading import Barrier, BrokenBarrierError, Event, local
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.common.prefill.prefill_chunk import SHUTDOWN_WORD
from models.demos.common.prefill.runners import host_return
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.common.prefill.runners.layer_completion_layout import layer_completion_layout
from models.demos.common.prefill.runners.stage_layout import BoundaryPair, StageLayout
from models.demos.common.prefill.runners.visit_plan import Visit, VisitPlan, configured_plan, streamed
from models.demos.deepseek_v3_d_p.tt.runners import output_check
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter


def pp8(**env):
    return configured_plan({"PREFILL_VISIT_PLAN": "glm54_pp8", **env}, GLM54Adapter())


def test_loop_stages_run_both_passes():
    p = pp8()
    assert [v.stage for v in p.visits] == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
    assert [pos for v in p.visits for pos in range(v.start, v.stop)] == list(range(106))
    assert [p.rank_slice(i).num_layers for i in range(8)] == [13, 13, 7, 7, 7, 7, 12, 12]
    assert [(p.rank_slice(i).first_layer, p.rank_slice(i).loop_passes) for i in (1, 2, 5, 6)] == [
        (13, ()),
        (26, (1, 2)),
        (47, (1, 2)),
        (54, ()),
    ]
    for i in range(2, 6):
        # The second pass of a loop layer completes 28 positions after its first.
        ids = p.ack_ids(i)
        assert ids[7:] == [x + 28 for x in ids[:7]]
    # Only first passes inherit top-k. The input of the loop travels up to gate 1.
    assert [v.seed for v in p.visits] == [None, 10, None, 30, 38, 46] + [None] * 6
    assert [i for i, v in enumerate(p.visits) if v.gate_input] == [3, 4, 5]


def test_pp8_returns_through_host_memory():
    p = pp8()
    assert p.host_visit == 6 and (p.visits[5].stage, p.visits[6].stage) == (5, 2)
    assert p.links == tuple((i, i + 1) for i in range(7))
    # A chunk every two rounds. S2 holds one from round 2 to round 7, and receives only its first visit over a link.
    assert (p.interval, p.depth, p.followers) == (2, 3, 2)
    steps = p.stream(2)
    assert [next(steps) for _ in range(3)] == [(None, (2, 0)), ((2, 0), None), (None, (2, 1))]
    assert [next(steps) for _ in range(4)][-1] == ((6, 0), (2, 3))


def test_stream_steps():
    # Stage 3 takes chunk 0's second visit in the round in which it runs chunk 2's first.
    steps = pp8().stream(3)
    assert [next(steps) for _ in range(7)] == [
        (None, (3, 0)),
        ((3, 0), None),
        (None, (3, 1)),
        ((3, 1), None),
        (None, (3, 2)),
        ((3, 2), (7, 0)),
        ((7, 0), (3, 3)),
    ]


@pytest.mark.parametrize(
    "starts,message",
    [
        (range(12), "run two visits"),
        ((0, 1, 1, *range(3, 12)), "increasing rounds"),
        ((0, 1, 2, 3, 4, 5, 7, 10, 11, 12, 13, 14), "overwrite a waiting"),
        ((0, 1, 3), "expected 12"),
    ],
)
def test_stream_rejects_a_conflicting_order(starts, message, expect_error):
    with expect_error(ValueError, message):
        streamed(pp8(), 2, tuple(starts))


def test_reverse_seam():
    layout = StageLayout((1, 2, 1))
    assert layout.boundary_pairs(2, 4, receiver_stage=1) == [BoundaryPair(3, 1, (0, 2)), BoundaryPair(3, 2, (2, 4))]
    assert layout.boundary_pairs(1, 4, receiver_stage=0) == [BoundaryPair(1, 0, (0, 2)), BoundaryPair(2, 0, (2, 4))]


@pytest.mark.parametrize(
    "override",
    [
        {"PREFILL_PP_LAYER_COUNTS": "53,53"},
        {"PREFILL_PP_LAYER_OFFSET": "1"},
        {"PREFILL_VISIT_PLAN": "glm54_pp3"},
        {"PREFILL_NUM_LAYERS": "78"},
    ],
)
def test_reject_ambiguous_config(override, expect_error):
    with expect_error(ValueError, "PREFILL_|complete pass schedule"):
        pp8(**override)


class Link:
    """A directed link with one receiver buffer. A lease stays pending until its direct write drains."""

    def __init__(self, stalled, proceed):
        self.grant, self.sent, self.drained = Event(), Event(), Event()
        self.stalled, self.proceed = stalled, proceed
        self.record = None
        self.rx = SimpleNamespace(release_fabric_links=self.allow, wait_for_fabric_links=self.finish, link=self)
        self.tx = SimpleNamespace(release_fabric_links=self.sent.set, wait_for_fabric_links=self.reclaim, link=self)

    @property
    def leased(self):
        return any(event.is_set() for event in (self.grant, self.sent, self.drained))

    def allow(self):
        assert not self.grant.is_set()
        self.grant.set()

    def drain(self):
        assert self.grant.is_set() and self.sent.wait(5)
        if self.record[1]["visit"] == 1 and not self.stalled.is_set():
            self.stalled.set()
            assert self.proceed.wait(5)
        return self.record

    def finish(self):
        assert self.record is not None
        self.record = None
        self.sent.clear()
        self.grant.clear()
        self.drained.set()

    def reclaim(self):
        assert self.drained.wait(5)
        self.drained.clear()


def _send(service, segments, rank, meta, trace, **kwargs):
    """``trace``: the output buffer of the visit that a traced send reads. An end record sends the link's buffers."""
    link = service.link
    assert not link.sent.is_set() and link.record is None
    link.record = (list(trace or segments[0]), dict(meta))


def _recv(service, into, **kwargs):
    into[:], meta = service.link.drain()
    return into, [], meta


def _visit_io(plan, stage, **fields):
    io = runner._VisitIO.__new__(runner._VisitIO)
    defaults = dict(
        h2d=None, host=None, returns=None, rx={}, tx={}, inbox={}, sends={}, drains={}, epoch=0, shared_mesh=False
    )
    io.taken = 0
    vars(io).update(defaults, plan=plan, stage=stage, rank=stage, mesh=None, **fields)
    return io


@pytest.fixture
def host_only(monkeypatch):
    for name in ("synchronize_device", "event_synchronize"):
        monkeypatch.setattr(runner.ttnn, name, lambda _: None)
    monkeypatch.setattr(runner.ttnn, "record_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda x: [x])
    monkeypatch.setattr(runner, "_with_hang_timeout", lambda _: nullcontext())
    for name, value in dict(FORWARD_CHUNKS=1, MTP_LEVELS=0, _shutdown=False).items():
        monkeypatch.setattr(runner, name, value)


def _host_returns(monkeypatch, plan, hosts_per_stage, segments=1):
    """{rank: its end of the host return}, connected over loopback. A host tensor is {chip: its bytes}."""
    layout, wire = StageLayout(hosts_per_stage), Queue()
    rows, cols = 4, 2

    def read(src, dst, blocking):
        for (r, c), data in dst.items():
            data.view(np.int64)[:] = src[0] * 100 + r * cols + c

    def write(src, dst):
        words = [{int(w) for w in src[r, c].view(np.int64)} for r in range(rows) for c in range(cols)]
        value = min(words[0]) // 100
        assert words == [{value * 100 + chip} for chip in range(rows * cols)], "a chip got another chip's bytes"
        dst[:] = [value]

    fakes = dict(
        MeshCoordinate=lambda *at: at,
        MeshCoordinateRange=lambda first, last: (first, last),
        host_tensor_from_bytes=lambda data, spec: data,
        from_local_host_shards=lambda shards, mesh, topology: shards,
        distributed_context_send_bytes=lambda data, rank, tag: wire.put(data),
        distributed_context_recv_bytes=lambda size, rank, tag: wire.get(timeout=5),
        copy_device_to_host_tensor=read,
        copy_host_to_device_tensor=write,
    )
    for name, fake in fakes.items():
        monkeypatch.setattr(runner.ttnn, name, fake)
    monkeypatch.setenv("PREFILL_LOOP_RETURN_INTERFACE", "lo")
    monkeypatch.setattr(runner, "GLOBAL_MESH_SHAPE", (rows, cols))
    segment = SimpleNamespace(padded_shape=(4, 4), dtype=runner.ttnn.uint32, spec=None, tensor_topology=lambda: None)
    source, target = (plan.visits[i].stage for i in (plan.host_visit - 1, plan.host_visit))
    ranks = [*layout.ranks_of(target), *layout.ranks_of(source)]
    with ThreadPoolExecutor(len(ranks)) as pool:
        return dict(
            zip(ranks, pool.map(lambda r: runner._HostReturn(plan, layout, r, None, [segment] * segments), ranks))
        )


def test_host_return_from_two_hosts_keeps_every_chips_bytes(monkeypatch, host_only):
    ends = _host_returns(monkeypatch, pp8(), (1, 1, 1, 1, 1, 2, 1, 1), segments=2)
    waited = []
    monkeypatch.setattr(runner.ttnn, "record_event", lambda mesh, device_range: waited.append(device_range))
    receiver, *senders = ends.values()
    for chunk in range(4):
        record = host_return.Record(0, chunk, 0, 0, 32, 0)
        receiver.receiver.reserve(record)
        for end in senders:
            end.send(record, [[chunk + 1], [chunk + 51]])
        inbox = [[], []]
        assert receiver.take(chunk, inbox) == 0 and inbox == [[chunk + 1], [chunk + 51]]
    assert waited == [((0, 0), (1, 1)), ((2, 0), (3, 1))] * 4  # Each host waits for its own chips only.
    for end in ends.values():
        end.close()


def test_input_waiting_counts_transfers_across_the_wrap(monkeypatch):
    step, pushed = 3 * 2**20, []
    monkeypatch.setattr(runner.ttnn, "MeshCoordinate", lambda *at: at)
    monkeypatch.setattr(runner.ttnn.experimental.reload, "read_core_l1", lambda *args: [pushed[-1] % 2**32])
    io = _visit_io(pp8(), 0, arrived=SimpleNamespace(core=(0, 0), addr=0, step=step))
    for io.taken in (0, 1, 2**32 // step, 2**32 // step + 1):
        pushed.append(io.taken * step)
        assert not io._input_waiting()
        pushed.append((io.taken + 1) * step)
        assert io._input_waiting()


@pytest.mark.parametrize("fault", [None, "gaps", "visit", "visit2", "sender", "receiver", "idle"])
def test_stages_serve_in_order_without_agreement(monkeypatch, host_only, fault, expect_error):
    """Run every stage's serving loop on a host thread. Each follows its own steps and blocks only on its links."""
    p = pp8()
    stages, last = p.num_stages, len(p.visits) - 1
    workers = local()
    barrier = Barrier(stages, timeout=8)
    gathered = [0] * stages
    source, completed = Queue(), Queue()
    stalled, proceed = Event(), Event()
    lanes = {}

    def gather(x):
        gathered[workers.stage] = x
        barrier.wait()
        result = list(gathered)
        barrier.wait()
        return result

    def read(*args, **kwargs):
        words = source.get(timeout=6)
        return [words[1]], None, runner._meta_from_words(words)

    def provided(start):
        return start // 32 % 2

    def visit(i, lane, inputs, caches, slot, start, end, provided_levels):
        assert inputs[0] == [start] and provided_levels == provided(start)
        # Before the loop return, or in an owner's second pass.
        if (fault, i, start) in (("visit", stages // 2, 64), ("visit2", last - 3, 64)):
            raise ValueError("bad visit")
        if (i + 1, start) == (p.host_visit, 64) and fault in ("sender", "receiver"):
            ends[fault].shutdown(host_return.socket.SHUT_RDWR)
        # An owner's first visit saves the lane state that its second restores. No chunk may use the lane in between.
        stage = p.visits[i].stage
        if len(p.local(stage)) == 2:
            if (stage, lane) in lanes:
                assert lanes.pop((stage, lane)) == start and i > stage
            else:
                assert i == stage
                lanes[stage, lane] = start
        if i == last:
            completed.put(start)
            return []
        outputs[i][:] = inputs[0]
        return [outputs[i]]

    returns = _host_returns(monkeypatch, p, (1,) * stages)
    (link,) = returns[2].receiver._links.values()
    ends = {"receiver": link, "sender": returns[5].sender._sock}
    links = {edge: Link(stalled, proceed) for edge in p.links}
    outputs = {i: [None] for i in range(len(p.visits))}
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", gather)
    monkeypatch.setattr(runner.ttnn, "distributed_context_barrier", barrier.wait)
    monkeypatch.setattr(runner, "_socket_next", read)
    monkeypatch.setattr(runner._VisitIO, "_input_waiting", lambda _: not source.empty())
    monkeypatch.setattr(runner, "MTP_LEVELS", 1)
    monkeypatch.setattr(runner, "mtp_provided_levels", lambda ids, meta: provided(meta["actual_start"]))
    monkeypatch.setattr(runner, "_d2d_send", _send)
    monkeypatch.setattr(runner, "_d2d_recv", _recv)
    monkeypatch.setattr(runner, "_fill_send_record", lambda *args: None)
    monkeypatch.setattr(runner._VisitIO, "_capture", lambda *args: None)

    def serve(stage):
        workers.stage = stage
        inputs = {i: [None] for i, v in enumerate(p.visits) if v.stage == stage}
        io = _visit_io(
            p,
            stage,
            host=stage == 0 or None,
            returns=returns.get(stage),
            inbox={i: [buffer] for i, buffer in inputs.items()},
            drains=inputs,
            sends=outputs,
            rx={k: (l.rx, None) for k, l in links.items() if k[1] == stage},
            tx={
                k: (l.tx, runner.SocketBuffers(None, tokens=[None], extras=[]))
                for k, l in links.items()
                if k[0] == stage
            },
        )
        return io.run(SimpleNamespace(run_visit=visit), None)

    with ThreadPoolExecutor(max_workers=stages) as pool:
        jobs = [pool.submit(serve, s) for s in range(stages)]
        if fault == "idle":
            source.put([SHUTDOWN_WORD] * 3)
            assert [j.result(timeout=8) for j in jobs] == [{}] * stages
            return
        source.put([0, 0, 32])
        source.put([0, 0, 0])
        assert stalled.wait(5)
        assert links[0, 1].grant.is_set() and not links[0, 1].drained.is_set()
        assert completed.empty()
        proceed.set()
        assert completed.get(timeout=6) == 0  # producer withholds the measured request until the warm-up retires
        starts = range(0, 32 * 12, 32)
        if fault == "gaps":
            # The producer waits for all it sent, with no end record.
            waiting = iter(starts)
            for burst in (1, 1, 2, 3, 1, 4):
                sent = list(islice(waiting, burst))
                for start in sent:
                    source.put([0, start, start + 32])
                assert [completed.get(timeout=6) for _ in sent] == sent
            starts = range(starts.stop, 32 * 14, 32)
        for start in starts:
            source.put([0, start, start + 32])
        source.put([0, 0, 0])
        if fault not in (None, "gaps"):
            for job in jobs:
                with expect_error(RuntimeError, "a visit failed"):
                    job.result(timeout=8)
            # Chunks ahead of the failure may finish. Nothing completes after it.
            assert list(completed.queue) in ([], [0], [0, 32])
        else:
            source.put([SHUTDOWN_WORD] * 3)
            assert [j.result(timeout=8) for j in jobs] == [{}] * (stages - 1) + [{0: starts.stop}]
            assert list(completed.queue) == list(starts)
            assert not lanes
    assert not any(link.leased for link in links.values())
    for end in returns.values():
        end.close()


def test_a_failure_on_one_host_of_a_shared_mesh_ends_that_host(monkeypatch, host_only):
    """One of stage 1's two hosts loses its return socket. It must not skip a visit that the other one enters."""
    plan = streamed(VisitPlan(None, (Visit(0, 0, 1), Visit(1, 1, 2), Visit(0, 2, 3))), 2, (0, 1, 3))
    ends = _host_returns(monkeypatch, plan, (1, 2))
    link = SimpleNamespace(release_fabric_links=lambda: None, wait_for_fabric_links=lambda: None)
    collective = Barrier(2, timeout=5)
    arrivals, entered, exited = {1: Queue(), 2: Queue()}, {1: [], 2: []}, []
    rank_of = local()

    def exit_rank():
        exited.append((rank_of.rank, sys.exc_info()[0]))
        collective.abort()  # The launcher stops the other ranks.
        raise SystemExit

    def visit(i, lane, inputs, caches, slot, start, end, provided_levels):
        chunk = start // 32
        entered[rank_of.rank].append(chunk)
        collective.wait()
        if (rank_of.rank, chunk) == (2, 1):
            ends[2].sender._sock.shutdown(host_return.socket.SHUT_RDWR)
        return [[chunk + 1]]

    monkeypatch.setattr(runner, "exit_rank", exit_rank)

    def serve(rank):
        rank_of.rank = rank
        io = _visit_io(plan, 1, returns=ends[rank], rx={(0, 1): (link, None)}, inbox={1: [[0]]}, shared_mesh=True)
        io._receive = lambda _: arrivals[rank].get(timeout=5)
        io._stream_epoch(SimpleNamespace(run_visit=visit), None, {})

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(serve, rank) for rank in (1, 2)]
        for chunk in range(6):
            key = dict(slot_id=0, actual_start=32 * chunk, actual_end=32 * chunk + 32, provided_levels=0)
            for queue in arrivals.values():
                queue.put(dict(key, visit=1, lane=chunk % plan.depth, status=0))
        assert [type(job.exception(timeout=10)) for job in jobs] == [SystemExit] * 2
    assert exited == [(2, host_return.HostReturnError), (1, BrokenBarrierError)]
    assert entered[2] == list(range(len(entered[2])))
    for end in ends.values():
        end.close()


def test_exit_rank_reports_the_failure_and_skips_teardown():
    code = """
from models.demos.common.prefill.runners.runner_utils import exit_rank, install_crash_diagnostics
install_crash_diagnostics()
try:
    raise ValueError("bad visit")
except ValueError:
    exit_rank()
finally:
    print("teardown")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 1 and "teardown" not in done.stdout
    assert "ValueError: bad visit" in done.stderr and "PREFILL_UNCAUGHT_EXCEPTION: ValueError" in done.stderr


def test_a_receiver_that_cannot_listen_fails_the_senders(monkeypatch, host_only):
    real, raised = runner._HostReturn, {}

    def connect(*args):
        monkeypatch.setenv("PREFILL_LOOP_RETURN_INTERFACE", "no-such-link")
        try:
            real(*args)
        except Exception as error:
            raised[args[2]] = type(error)

    monkeypatch.setattr(runner, "_HostReturn", connect)
    _host_returns(monkeypatch, pp8(), (1, 1, 1, 1, 1, 2, 1, 1))
    assert raised == {2: OSError, 5: host_return.HostReturnError, 6: host_return.HostReturnError}


@pytest.mark.parametrize("levels", [0, 1])
def test_visit_words_are_read_at_their_own_offset(monkeypatch, levels):
    for name, value in dict(FORWARD_CHUNKS=1, MTP_LEVELS=levels, MTP_LEVEL_WORDS=levels, REVISITS=True).items():
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(runner, "_first_local_shard", lambda record: record)
    sent = dict(runner._meta_from_words([3, 64, 96]), provided_levels=levels, visit=7, lane=2, status=4)
    record = torch.cat([runner._metadata_record_words(sent).flatten(), torch.tensor([11, 12], dtype=torch.int32)])
    assert runner._decode_metadata(record, with_provided_levels=bool(levels), with_visit=True) == sent


def test_failed_epoch_keeps_no_reference_to_the_links(host_only):
    """A host that failed must free its services when its stage peer does, without a garbage collection."""
    steps = [((0, 0), None), ((0, 1), None)]
    stage = SimpleNamespace(stage=0)
    plan = SimpleNamespace(visits=[stage], depth=1, followers=0, host_visit=None, stream=lambda _: iter(steps))
    io = _visit_io(plan, 0)
    meta = dict(slot_id=0, actual_start=0, actual_end=32, provided_levels=0)
    records = iter([(dict(meta, status=status), [[0]]) for status in (0, runner._STREAM_END)])
    io._read_stream = lambda: next(records)

    def fail(*args, **kwargs):
        raise ValueError("bad visit")

    gc.disable()
    try:
        message = None
        try:
            io._stream_epoch(SimpleNamespace(run_visit=fail), None, {})
        except RuntimeError as error:
            message = str(error)
        assert "ValueError: bad visit" in message
        alive = weakref.ref(io)
        del io
        assert alive() is None
    finally:
        gc.enable()


def test_revisited_completion_layout_with_mtp():
    p = pp8()
    split = [(p.local(s)[0].start, len(p.ack_ids(s))) for s in range(8)]
    for s, records in enumerate([13, 13, 14, 14, 14, 14, 12, 16]):
        layout = layer_completion_layout(split, s, extra_layers=4, pass_schedule=p.schedule, visit_plan=p)
        assert layout.completions_per_chunk == 110
        assert layout.rank_record_count == records
        assert layout.rank_layer_ids == p.ack_ids(s) + ([106, 107, 108, 109] if s == 7 else [])


def test_output_check_reads_only_the_rows_of_its_host(monkeypatch):
    mesh = SimpleNamespace(shape=(2, 2))
    kv = SimpleNamespace(storage=None, geometry=SimpleNamespace(logical_width=1), format=None)
    chips = [None, None, torch.tensor([1.0, float("nan")]), torch.tensor([2.0, 3.0])]
    monkeypatch.setattr(output_check, "_scalar", lambda mesh, x: x)
    monkeypatch.setattr(output_check, "_decode", lambda kv, t: t)
    ttnn = output_check.ttnn
    monkeypatch.setattr(ttnn.experimental.deepseek_prefill, "read_padded_kv_cache", lambda *a, **kw: chips)
    for name in ("get_device_tensors", "to_torch", "deallocate"):
        monkeypatch.setattr(ttnn, name, lambda t: t)
    args = dict(slot_extents={0: 8}, layer=0, num_layers=1, chunk_size=8, sp_axis=0, tp_axis=1)
    assert output_check.count_nonfinite_rows(kv, mesh, host_rows=(1, 2), **args) == (1, 4)

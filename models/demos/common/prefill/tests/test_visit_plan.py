# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The record order, ownership and credits used by the GLM-5.4 visit runner."""

import pytest

from models.demos.common.prefill.runners.stage_layout import BoundaryPair, StageLayout
from models.demos.common.prefill.runners.visit_plan import STREAM_STARTS, configured_plan, owner_visits, streamed


def plan(stages, depth=2):
    return configured_plan(
        {"PREFILL_VISIT_PLAN": f"glm54_pp{stages}", "PREFILL_INFLIGHT_DEPTH": str(depth)}, "glm_5_4", stages
    )


@pytest.mark.parametrize("stages,counts", [(2, [40, 38]), (8, [13, 13, 7, 7, 7, 7, 12, 12])])
def test_owner_and_completions(stages, counts):
    p = plan(stages)
    assert [p.rank_slice(i).num_layers for i in range(stages)] == counts
    assert sorted(ack for i in range(stages) for ack in p.ack_ids(i)) == list(range(106))
    for i in range(stages):
        # The second pass of a loop layer completes 28 positions after its first.
        ids = p.ack_ids(i)
        assert all(x - 28 in ids for x in ids if 54 <= x < 82)
    assert [pos for v in p.visits for pos in range(v.start, v.stop)] == list(range(106))


def test_gate_and_top_k_carries():
    pp2 = plan(2)
    assert [v.stage for v in pp2.visits] == [0, 1, 0, 1]
    assert [(v.seed, v.gate_input) for v in pp2.visits] == [(None, False), (38, True), (None, False), (None, False)]
    pp8 = plan(8)
    assert [v.stage for v in pp8.visits] == [0, 1, 2, 3, 4, 5, 4, 3, 2, 3, 4, 5, 6, 7]
    assert [v.stage for v in pp8.visits if v.transit] == [4, 3]
    assert [v.seed for v in pp8.visits if v.seed is not None] == [10, 30, 38, 46]
    assert [v.stage for v in pp8.visits if v.gate_input] == [3, 4, 5]


def test_balanced_plan_shares_the_edge_loop_layers():
    p = configured_plan({"PREFILL_VISIT_PLAN": "glm54_pp8_balanced"}, "glm_5_4", 8)
    assert [pos for v in p.visits for pos in range(v.start, v.stop)] == list(range(106))
    assert [len(p.ack_ids(i)) for i in range(8)] == [14, 13, 13, 12, 14, 13, 14, 13]
    assert [(p.rank_slice(i).first_layer, p.rank_slice(i).loop_passes) for i in (1, 2, 5, 6)] == [
        (14, (1,)),
        (26, (1, 2)),
        (46, (1, 2)),
        (51, (2,)),
    ]
    # S2 runs pass 2 of layer 26 on the KV rows and top-k S1 sends. S6 does the same for layers 51..53 from S5.
    assert p.link_extras((1, 2)) == (True, True, (26,))
    assert p.link_extras((5, 6)) == (True, True, (51, 52, 53))
    assert [v.seed for v in p.visits if v.kv_layers] == [26, 50]
    assert all(p.link_extras(link)[2] == () for link in p.links if link not in ((1, 2), (5, 6)))


def test_shared_edges_need_the_pass_1_state(expect_error):
    p = plan(8)
    types = ["full" if i in (0, 1, 2) or i % 4 == 2 else "shared" for i in range(78)]
    cuts = (13, 26, 33, 40, 47, 54, 66)
    assert owner_visits(p.schedule, types, cuts, 2).visits == p.visits
    with expect_error(ValueError, "without its pass-1 KV or top-k"):
        owner_visits(p.schedule, types, cuts, 2, (0, 5))  # layers 49..53 span two top-k groups


def test_pp8_router_sharing():
    p = plan(8, depth=4)
    assert [link for link in p.links if p.uses_forward_routers(link)] == [(4, 3)]
    for count in range(1, p.depth + 1):
        for operations in p.rounds(count):
            hops = [(p.visits[i].stage, p.visits[i + 1].stage) for i, _ in operations if i + 1 < len(p.visits)]
            if (4, 3) in hops:
                assert [hop for hop in hops if {3, 4}.intersection(hop)] == [(4, 3)]


def test_unrolled_handoff_unchanged():
    p = configured_plan({"PREFILL_VISIT_PLAN": "glm54_u4"}, "glm_5_4", 4)
    assert [v.stop for v in p.visits] == [26, 54, 82, 106]
    assert [v.stage for v in p.visits if v.handoff] == [2]
    for v in p.visits:
        assert p.rank_slice(v.stage) == p.schedule.rank_slice(v.start, v.stop - v.start)


@pytest.mark.parametrize("stages", [2, 8])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_one_credit_and_partial_drain(stages, depth):
    p = plan(stages, depth)
    # Single warm-up completes before further submissions. Reuse the very same buffers.
    links = dict.fromkeys(p.links)
    for count in [1, depth, *range(1, depth)]:
        ready = {(0, i) for i in range(count)}
        closed = []
        for operations in p.rounds(count):
            assert len({p.visits[i].stage for i, _ in operations}) == len(operations)
            receiving = set()
            for i, slot in operations:
                ready.remove((i, slot))
                if i + 1 == len(p.visits):
                    closed.append(slot)
                    continue
                dst = p.visits[i + 1].stage
                assert dst not in receiving
                receiving.add(dst)
                link = p.visits[i].stage, dst
                assert links[link] is None
                links[link] = (i + 1, slot)
            # Delay all drains until every direct write has landed, then drain in reverse.
            for link, packet in reversed(links.items()):
                if packet is not None:
                    assert packet not in ready
                    ready.add(packet)
                    links[link] = None
        assert not ready and closed == list(range(count))


def stream_plan(stages, interval, **env):
    env = {"PREFILL_VISIT_PLAN": f"glm54_pp{stages}", "PREFILL_VISIT_INTERVAL": str(interval), **env}
    return configured_plan(env, "glm_5_4", stages)


def test_stream_steps():
    p = stream_plan(2, 2)
    assert p.starts == (0, 1, 3, 4) and p.depth == 2
    # Stage 0 admits chunk 2 (round 4) before it runs the second pass of chunk 1 (round 5).
    steps = p.stream(0)
    assert [next(steps) for _ in range(6)] == [
        ((0, 0), None),
        (None, (2, 0)),
        ((0, 1), None),
        ((2, 0), (2, 1)),
        ((0, 2), None),
        ((2, 1), (2, 2)),
    ]


HOST = {"PREFILL_LOOP_RETURN": "host"}


def test_host_return_drops_the_transits_and_keeps_the_rounds():
    relay, host = stream_plan(8, 4), stream_plan(8, 4, **HOST)
    assert [v for v in relay.visits if not v.transit] == list(host.visits)
    assert host.starts == (0, 1, 2, 3, 6, 8, 12, 13, 16, 17, 18, 19)
    assert host.host_visit == 6 and relay.host_visit is None
    assert (host.visits[5].stage, host.visits[6].stage) == (5, 2)
    assert host.links == tuple((i, i + 1) for i in range(7))
    assert set(relay.links) - set(host.links) == {(5, 4), (4, 3), (3, 2)}
    assert host.depth == relay.depth == 3
    for stage in range(8):
        assert host.local(stage) == relay.local(stage) and host.ack_ids(stage) == relay.ack_ids(stage)
    for link in host.links:
        assert host.link_extras(link) == relay.link_extras(link)
    assert stream_plan(8, 2, PREFILL_VISIT_STARTS="0,1,2,3,4,6,7,8,9,11,12,13", **HOST).depth == 3
    assert stream_plan(8, 2, PREFILL_VISIT_STARTS="0,1,2,3,4,6,9,10,11,13,14,15", **HOST).depth == 4


@pytest.mark.parametrize("stages,interval,env", [*((*key, {}) for key in STREAM_STARTS), (8, 4, HOST), (8, 5, HOST)])
def test_stream_order_needs_no_agreement(stages, interval, env):
    """Each stage follows its own steps and blocks only on its links. A lane is never overwritten while in use."""
    p = stream_plan(stages, interval, **env)
    chunks = 40
    steps = [p.stream(s) for s in range(stages)]
    now = [next(s) for s in steps]
    sent, inbox, state, done = {}, {}, {}, []
    staged = [False] * stages
    while len(done) < chunks:
        moved = False
        for s in range(stages):
            run, take = now[s]
            if run and not staged[s]:
                i, chunk = run
                v = p.visits[i]
                if i:
                    assert inbox.pop((i, chunk % p.depth)) == chunk
                if not v.transit:
                    # The first visit of an owner saves the lane state that its last visit restores.
                    own = [j for j, w in enumerate(p.visits) if w.stage == s and not w.transit]
                    if i == own[0]:
                        assert (s, chunk % p.depth) not in state
                        state[s, chunk % p.depth] = chunk
                    assert state[s, chunk % p.depth] == chunk
                    if i == own[-1]:
                        del state[s, chunk % p.depth]
                if i + 1 == len(p.visits):
                    done.append(chunk)
                else:
                    link = s, p.visits[i + 1].stage
                    assert link not in sent
                    sent[link] = i + 1, chunk
                staged[s] = moved = True
            if take and sent.get((p.visits[take[0] - 1].stage, s)) == take:
                del sent[p.visits[take[0] - 1].stage, s]
                assert (take[0], take[1] % p.depth) not in inbox
                inbox[take[0], take[1] % p.depth] = take[1]
                now[s], moved = (run, None), True
                take = None
            sending = run and run[0] + 1 < len(p.visits) and (run[0] + 1, run[1]) in sent.values()
            if not take and not sending:
                now[s], staged[s], moved = next(steps[s]), False, True
        assert moved, now
    assert done == list(range(chunks))


@pytest.mark.parametrize(
    "interval,starts,message",
    [
        (2, (0, 1, 2, 3), "run two visits"),
        (3, (0, 1, 1, 2), "increasing rounds"),
        (0, (0, 1, 3, 4), "must be positive"),
        (2, (0, 1, 3), "expected 4"),
    ],
)
def test_stream_rejects_a_conflicting_order(interval, starts, message, expect_error):
    with expect_error(ValueError, message):
        streamed(plan(2), interval, starts)


def test_reverse_seam():
    layout = StageLayout((1, 2, 1))
    assert layout.boundary_pairs(2, 4, receiver_stage=1) == [BoundaryPair(3, 1, (0, 2)), BoundaryPair(3, 2, (2, 4))]
    assert layout.boundary_pairs(1, 4, receiver_stage=0) == [BoundaryPair(1, 0, (0, 2)), BoundaryPair(2, 0, (2, 4))]


@pytest.mark.parametrize(
    "override",
    [
        {"PREFILL_INFLIGHT_DEPTH": "0"},
        {"PREFILL_INFLIGHT_DEPTH": "5"},
        {"PREFILL_PP_LAYER_COUNTS": "40,38"},
        {"PREFILL_PP_LAYER_OFFSET": "1"},
        {"PREFILL_VISIT_PLAN": "glm54_pp8"},
        {"PREFILL_NUM_LAYERS": "78"},
        {"PREFILL_VISIT_STARTS": "0,1,3,4"},
        {"PREFILL_VISIT_INTERVAL": "2", "PREFILL_INFLIGHT_DEPTH": "2"},
        {"PREFILL_VISIT_INTERVAL": "7"},
        {"PREFILL_LOOP_RETURN": "host", "PREFILL_VISIT_INTERVAL": "2"},
        {"PREFILL_LOOP_RETURN": "fabric"},
    ],
)
def test_reject_ambiguous_config(override, expect_error):
    with expect_error(ValueError, "PREFILL_|complete pass schedule"):
        configured_plan({"PREFILL_VISIT_PLAN": "glm54_pp2", **override}, "glm_5_4", 2)


@pytest.mark.parametrize(
    "stages, interval, fault, route",
    [
        (2, 0, None, "relay"),
        (8, 0, None, "relay"),
        (2, 0, "marker", "relay"),
        (2, 0, "tag", "relay"),
        *((stages, interval, None, "relay") for stages, interval in STREAM_STARTS),
        (2, 2, "visit", "relay"),
        (8, 4, "visit", "relay"),
        (8, 4, "idle", "relay"),
        (8, 4, None, "host"),
        (8, 5, None, "host"),
        (8, 4, "visit", "host"),
        (8, 4, "visit2", "host"),
        (8, 4, "sender", "host"),
        (8, 4, "receiver", "host"),
        (8, 4, "idle", "host"),
    ],
)
def test_runner_waits_for_receives_and_flushes_warmup(monkeypatch, stages, interval, fault, route, expect_error):
    """Run the serving loop on host threads. A lease stays pending until its actual direct write drains."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from queue import Queue
    from threading import Barrier, Event, local
    from types import SimpleNamespace

    import numpy as np

    from models.demos.common.prefill.prefill_chunk import SHUTDOWN_WORD
    from models.demos.common.prefill.runners import host_return
    from models.demos.common.prefill.runners import prefill_runner as runner

    p = stream_plan(stages, interval, PREFILL_LOOP_RETURN=route) if interval else plan(stages, 4)
    workers = local()
    barrier = Barrier(stages, timeout=8)
    gathered = [0] * stages
    source, completed = Queue(), Queue()
    stalled, proceed = Event(), Event()

    def gather(x):
        gathered[workers.stage] = x
        barrier.wait()
        result = list(gathered)
        barrier.wait()
        return result

    class Link:
        def __init__(self):
            self.grant, self.sent, self.drained = Event(), Event(), Event()
            self.record = None
            self.rx = SimpleNamespace(release_fabric_links=self.allow, wait_for_fabric_links=self.finish, link=self)
            self.tx = SimpleNamespace(release_fabric_links=self.sent.set, wait_for_fabric_links=self.reclaim, link=self)

        def allow(self):
            assert not self.grant.is_set()
            self.grant.set()

        def drain(self):
            assert self.grant.is_set() and self.sent.wait(5)
            record = self.record
            if record[2]["visit"] == 1 and not stalled.is_set():
                stalled.set()
                assert proceed.wait(5)
            return record

        def finish(self):
            assert self.record is not None
            self.record = None
            self.sent.clear()
            self.grant.clear()
            self.drained.set()

        def reclaim(self):
            assert self.drained.wait(5)
            self.drained.clear()

    def send(service, segments, rank, meta, **kwargs):
        link = service.link
        assert not link.sent.is_set() and link.record is None
        packet = dict(meta)
        if fault == "tag":
            packet["lane"] += 1
        link.record = (list(segments[0]), [], packet)

    def read(*args, **kwargs):
        words = source.get(timeout=6)
        return [words[1]], None, runner._meta_from_words(words)

    def visit(i, lane, inputs, caches, slot, start, end, **kwargs):
        assert inputs == [[start]]
        # Before the return on the relay's path, or in the owner's second pass.
        if (fault, i, start) in (("visit", stages // 2, 64), ("visit2", len(p.visits) - 4, 64)):
            raise ValueError("bad visit")
        if (i + 1, start) == (p.host_visit, 64) and fault in ("sender", "receiver"):
            ends[fault].shutdown(host_return.socket.SHUT_RDWR)
        if i + 1 == len(p.visits):
            completed.put(start)
            return []
        return [Segment(t) for t in inputs]

    class Segment(list):
        spec = None

    class HostSegment:
        spec = None

        def __init__(self):
            self.data = np.zeros(1, np.int64)

    ends, returns = {}, {}
    if route == "host":
        server = host_return.listen("127.0.0.1")
        key = b"k" * 16, b"d" * 32
        with ThreadPoolExecutor(1) as pool:
            accepted = pool.submit(host_return.accept_all, server, *key, [(0, 4)], 5)
            ends["sender"] = host_return.connect(server.getsockname(), *key, (0, 4), 5)
            ends["receiver"] = accepted.result()[0, 4]
        server.close()
        for stage in (5, 2):
            end = returns[stage] = runner._HostReturn.__new__(runner._HostReturn)
            end.visit, end.mesh, end.rank, end.timeout, end._local = p.host_visit, None, stage, 5, None
            end.hosts = [[HostSegment()] for _ in range(p.depth)]
            end.sender = end.receiver = None
            data = [lane[0].data for lane in end.hosts]
            if stage == 5:
                end.sender = host_return.ReturnSender(ends["sender"], key[0], (0, 4), [[d] for d in data])
            else:
                lanes = [{(0, 4): [d]} for d in data]
                end.receiver = host_return.ReturnReceiver({(0, 4): ends["receiver"]}, key[0], lanes)
    monkeypatch.setattr(
        runner.ttnn, "copy_device_to_host_tensor", lambda src, dst, blocking: dst.data.__setitem__(0, src[0])
    )
    monkeypatch.setattr(
        runner.ttnn, "copy_host_to_device_tensor", lambda src, dst: dst.__setitem__(slice(None), src.data.tolist())
    )
    monkeypatch.setattr(runner.ttnn, "record_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.ttnn, "event_synchronize", lambda _: None)
    links = {edge: Link() for edge in p.links}
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", gather)
    monkeypatch.setattr(runner.ttnn, "distributed_context_barrier", barrier.wait)
    monkeypatch.setattr(runner.ttnn, "copy", lambda a, b: b.__setitem__(slice(None), a))
    monkeypatch.setattr(runner.ttnn, "synchronize_device", lambda _: None)
    monkeypatch.setattr(runner, "_socket_next", read)
    monkeypatch.setattr(runner, "_d2d_send", send)
    monkeypatch.setattr(runner, "_d2d_recv", lambda service, sock, **kwargs: service.link.drain())
    monkeypatch.setattr(runner, "_fill_send_record", lambda *args: None)
    monkeypatch.setattr(runner, "_with_hang_timeout", lambda _: nullcontext())
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", 1)
    monkeypatch.setattr(runner, "MTP_LEVELS", 0)
    monkeypatch.setattr(runner, "_shutdown", False)

    def serve(stage):
        workers.stage = stage
        io = runner._VisitIO.__new__(runner._VisitIO)
        io.stage = io.rank = stage
        io.host = stage == 0 or None
        io.h2d = io.mesh = None
        io.returns = returns.get(stage)
        io.epoch = 0
        io.sends, io.drains = {}, {}
        io.plan = p
        io._capture = lambda *args: None
        io.inbox = {(i, lane): [[]] for i, v in enumerate(p.visits) if v.stage == stage for lane in range(p.depth)}
        io.rx = {k: (l.rx, None) for k, l in links.items() if k[1] == stage}
        io.tx = {k: (l.tx, runner.SocketBuffers(None, tokens=[], extras=[])) for k, l in links.items() if k[0] == stage}
        return io.run(SimpleNamespace(run_visit=visit), None)

    with ThreadPoolExecutor(max_workers=stages) as pool:
        jobs = [pool.submit(serve, s) for s in range(stages)]
        if fault == "marker":
            source.put([0, 0, 0])
            for job in jobs:
                with expect_error(RuntimeError, "invalid visit group"):
                    job.result(timeout=8)
            return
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
        if fault == "tag":
            for job in jobs:
                with expect_error(RuntimeError, "failed to drain visits"):
                    job.result(timeout=8)
            assert not any(l.grant.is_set() or l.sent.is_set() for l in links.values())
            return
        assert completed.get(timeout=6) == 0  # producer withholds the measured request until the warm-up retires
        for i in range(6):
            source.put([0, 32 * i, 32 * i + 32])
        source.put([0, 0, 0])
        if fault in ("visit", "visit2", "sender", "receiver"):
            for job in jobs:
                with expect_error(RuntimeError, "a visit failed"):
                    job.result(timeout=8)
            # Chunks ahead of the failure may finish. Nothing completes after it, and no link stays leased.
            assert list(completed.queue) in ([], [0], [0, 32])
            assert not any(l.grant.is_set() or l.sent.is_set() or l.drained.is_set() for l in links.values())
            return
        source.put([SHUTDOWN_WORD] * 3)
        assert [j.result(timeout=8) for j in jobs] == [{}] * (stages - 1) + [{0: 192}]
    assert list(completed.queue) == [0, 32, 64, 96, 128, 160]
    assert all(not l.grant.is_set() and not l.sent.is_set() and not l.drained.is_set() for l in links.values())
    for end in returns.values():
        end.close()


def test_failed_epoch_keeps_no_reference_to_the_links(monkeypatch):
    """A host that failed must free its services when its stage peer does, without a garbage collection."""
    import gc
    import weakref
    from contextlib import nullcontext
    from types import SimpleNamespace

    from models.demos.common.prefill.runners import prefill_runner as runner

    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda x: [x])
    monkeypatch.setattr(runner.ttnn, "synchronize_device", lambda _: None)
    monkeypatch.setattr(runner, "_with_hang_timeout", lambda _: nullcontext())
    monkeypatch.setattr(runner, "D2D_TIMING", False)
    one = SimpleNamespace(stage=0, transit=False)
    io = runner._VisitIO.__new__(runner._VisitIO)
    io.stage = io.rank = 0
    io.mesh = io.returns = None
    io.epoch = 0
    io.plan = SimpleNamespace(
        visits=[one], depth=1, host_visit=None, stream=lambda _: iter([((0, 0), None), ((0, 1), None)])
    )
    meta = dict(slot_id=0, actual_start=0, actual_end=32, provided_levels=0)
    records = iter([(dict(meta, status=0), [[0]]), (dict(meta, status=runner._STREAM_END), [[0]])])
    io._read_stream = lambda before_read=None: next(records)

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


def test_visit_clock_records_events_on_local_rows_only(monkeypatch):
    from types import SimpleNamespace

    from models.demos.common.prefill.runners import prefill_runner as runner

    ranges, waited = [], []
    monkeypatch.setattr(
        runner.ttnn, "record_event", lambda mesh, device_range: ranges.append(device_range) or len(ranges)
    )
    monkeypatch.setattr(runner.ttnn, "event_synchronize", waited.append)
    clock = runner._VisitClock(SimpleNamespace(shape=(4, 4)), 2, (2, 4))
    clock.start()
    clock.computed(1, 0, dict(slot_id=0, actual_start=0, status=0))
    clock.settle()
    clock.settle()
    assert waited == [1]
    local = runner.ttnn.MeshCoordinateRange(runner.ttnn.MeshCoordinate(2, 0), runner.ttnn.MeshCoordinate(3, 3))
    assert ranges == [local]


def test_visit_clock_counts_a_dispatch_that_blocks_the_host(monkeypatch):
    from types import SimpleNamespace

    from models.demos.common.prefill.runners import prefill_runner as runner

    now, logged = [10.0], []
    monkeypatch.setattr(runner.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(runner.ttnn, "record_event", lambda mesh, device_range: None)
    monkeypatch.setattr(runner.ttnn, "event_synchronize", lambda event: now.__setitem__(0, max(now[0], 10.080)))
    monkeypatch.setattr(runner._VisitClock, "_log", lambda self, visit, lane, meta, what: logged.append((visit, what)))
    clock = runner._VisitClock(SimpleNamespace(shape=(4, 4)), 0, (0, 4))
    now[0] = 10.005
    clock.received(0, 0, {})
    clock.start()
    now[0] = 10.050
    clock.computed(0, 0, {})
    clock.start()  # Dispatched before the first visit was seen complete.
    clock.computed(1, 0, {})
    clock.settle()
    assert logged == [
        (0, "receive_ms=5.000 begin=10.000000"),
        (0, "compute_ms=75.000 begin=10.005000"),
        (1, "compute_ms=0.000 begin=10.080000"),
    ]


def test_revisited_completion_layout_with_mtp():
    from models.demos.common.prefill.runners.layer_completion_layout import layer_completion_layout

    p = plan(2)
    for s in range(2):
        layout = layer_completion_layout([(0, 54), (40, 52)], s, extra_layers=4, pass_schedule=p.schedule, visit_plan=p)
        assert layout.completions_per_chunk == 110
        assert layout.rank_record_count == [54, 56][s]
        assert layout.rank_layer_ids == p.ack_ids(s) + ([106, 107, 108, 109] if s else [])


def test_partial_end_snapshot_orders_sp_then_tp_and_discards_padding(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from models.demos.deepseek_v3_d_p.tt.runners import output_check as check

    def read(storage, slot, offset, **kwargs):
        assert kwargs["first_layer"] == 2 and kwargs["num_read_layers"] == 2
        assert kwargs["cluster_axis"] == 0 and kwargs["tp_axis"] == 1
        # [chip 0 trunk, chip 0 MTP], then the other three chips in SP-major order.
        return [torch.tensor([i, i + 1, 100 + i, 101 + i]) for i in range(offset, offset + 8, 2)]

    kv = SimpleNamespace(storage=None, geometry=SimpleNamespace(logical_width=1))
    monkeypatch.setattr(check, "_scalar", lambda mesh, x: x)
    monkeypatch.setattr(check.ttnn.experimental.deepseek_prefill, "read_padded_kv_cache", read)
    monkeypatch.setattr(check.ttnn, "get_device_tensors", lambda rows: rows)
    monkeypatch.setattr(check.ttnn, "to_torch", lambda t: t)
    monkeypatch.setattr(check.ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(check, "_decode", lambda kv, t: t)
    mesh = SimpleNamespace(shape=(2, 2))
    shape = dict(slot_lengths={0: 11, 1: 5}, chunk_size=8, num_layers=4, trunk_layers=3)
    check.save_glm54_snapshot(tmp_path / "whole.pt", kv, mesh, **shape)
    whole = torch.load(tmp_path / "whole.pt", weights_only=True)
    for slot, length in shape["slot_lengths"].items():
        assert whole[slot]["positions"] == whole[slot]["trunk"].flatten().tolist() == list(range(length))
        assert whole[slot]["mtp"].flatten().tolist() == list(range(100, 100 + length))
    # Two hosts of one stage each keep their own rows.
    for host, kept in enumerate(([0, 1, 2, 3, 8, 9, 10], [4, 5, 6, 7])):
        check.save_glm54_snapshot(tmp_path / f"h{host}", kv, mesh, host_rows=(host, host + 1), **shape)
        part = torch.load(tmp_path / f"h{host}", weights_only=True)
        assert part[0]["positions"] == part[0]["trunk"].flatten().tolist() == kept


def test_output_check_counts_only_the_local_valid_positions(monkeypatch):
    from types import SimpleNamespace

    import torch

    from models.demos.deepseek_v3_d_p.tt.runners import output_check as check

    mesh = SimpleNamespace(shape=(2, 2))
    kv = SimpleNamespace(storage=None, geometry=SimpleNamespace(logical_width=1), format=None)
    chips = [None, None, torch.tensor([1.0, float("nan")]), torch.tensor([float("nan")] * 2)]
    monkeypatch.setattr(check, "_scalar", lambda mesh, x: x)
    monkeypatch.setattr(check.ttnn.experimental.deepseek_prefill, "read_padded_kv_cache", lambda *a, **kw: chips)
    monkeypatch.setattr(check.ttnn, "get_device_tensors", lambda rows: rows)
    monkeypatch.setattr(check.ttnn, "to_torch", lambda t: t)
    monkeypatch.setattr(check.ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(check, "_decode", lambda kv, t: t)
    args = dict(layer=0, num_layers=1, chunk_size=8, sp_axis=0, tp_axis=1, host_rows=(1, 2), valid_tokens_only=True)
    assert check.count_nonfinite_rows(kv, mesh, slot_extents={0: 5}, **args) == (0, 1)
    assert check.count_nonfinite_rows(kv, mesh, slot_extents={0: 6}, **args) == (1, 2)
    check.check_output_finite(1, kv, mesh, slot_extents={0: 3}, **args)

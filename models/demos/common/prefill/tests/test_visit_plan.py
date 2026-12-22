# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The record order, ownership and credits used by the GLM-5.4 visit runner."""

import pytest

from models.demos.common.prefill.runners.stage_layout import BoundaryPair, StageLayout
from models.demos.common.prefill.runners.visit_plan import configured_plan


def plan(stages, depth=2):
    return configured_plan(
        {"PREFILL_VISIT_PLAN": f"glm54_pp{stages}", "PREFILL_INFLIGHT_DEPTH": str(depth)}, "glm_5_4", stages
    )


@pytest.mark.parametrize("stages,counts", [(2, [40, 38]), (8, [13, 13, 7, 7, 7, 7, 12, 12])])
def test_owner_and_completions(stages, counts):
    p = plan(stages)
    assert [p.rank_slice(i).num_layers for i in range(stages)] == counts
    assert sorted(ack for i in range(stages) for ack in p.ack_ids(i)) == [*range(78), *range(104, 132)]
    for i in range(stages):
        ids = p.ack_ids(i)
        assert all(x - 78 in ids for x in ids if x >= 104)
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
    ],
)
def test_reject_ambiguous_config(override, expect_error):
    with expect_error(ValueError, "PREFILL_|complete pass schedule"):
        configured_plan({"PREFILL_VISIT_PLAN": "glm54_pp2", **override}, "glm_5_4", 2)


@pytest.mark.parametrize("stages, fault", [(2, None), (8, None), (2, "marker"), (2, "tag")])
def test_runner_waits_for_receives_and_flushes_warmup(monkeypatch, stages, fault, expect_error):
    """Run the serving loop on host threads. A lease stays pending until its actual direct write drains."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from queue import Queue
    from threading import Barrier, Event, local
    from types import SimpleNamespace

    from models.demos.common.prefill.prefill_chunk import SHUTDOWN_WORD
    from models.demos.common.prefill.runners import prefill_runner as runner

    p = plan(stages, 4)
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
            self.grant.clear()
            self.drained.set()

        def reclaim(self):
            assert self.drained.wait(5)
            self.drained.clear()
            self.sent.clear()

    def send(service, segments, rank, meta, **kwargs):
        link = service.link
        assert not link.sent.is_set() and link.record is None
        packet = dict(meta)
        if fault == "tag":
            packet["lane"] += 1
        link.record = (list(segments[0]), [], packet)

    def read(*args):
        words = source.get(timeout=6)
        return [words[1]], None, runner._meta_from_words(words)

    def visit(i, lane, inputs, caches, slot, start, end, **kwargs):
        assert inputs == [[start]]
        if i + 1 == len(p.visits):
            completed.put(start)
            return []
        return inputs

    links = {edge: Link() for edge in p.links}
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", gather)
    monkeypatch.setattr(runner.ttnn, "distributed_context_barrier", barrier.wait)
    monkeypatch.setattr(runner.ttnn, "copy", lambda a, b: b.__setitem__(slice(None), a))
    monkeypatch.setattr(runner.ttnn, "clone", list)
    monkeypatch.setattr(runner.ttnn, "synchronize_device", lambda _: None)
    monkeypatch.setattr(runner, "_socket_next", read)
    monkeypatch.setattr(runner, "_d2d_send", send)
    monkeypatch.setattr(runner, "_d2d_recv", lambda service, sock: service.link.drain())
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
        source.put([SHUTDOWN_WORD] * 3)
        assert [j.result(timeout=8) for j in jobs] == [{}] * (stages - 1) + [{0: 192}]
    assert list(completed.queue) == [0, 32, 64, 96, 128, 160]
    assert all(not l.grant.is_set() and not l.sent.is_set() and not l.drained.is_set() for l in links.values())


def test_revisited_completion_layout_with_mtp():
    from models.demos.common.prefill.runners.layer_completion_layout import layer_completion_layout

    p = plan(2)
    for s in range(2):
        layout = layer_completion_layout([(0, 54), (40, 52)], s, extra_layers=4, pass_schedule=p.schedule, visit_plan=p)
        assert layout.completions_per_chunk == 110
        assert layout.rank_record_count == [54, 56][s]
        assert layout.rank_layer_ids == p.ack_ids(s) + ([78, 79, 80, 81] if s else [])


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
    path = tmp_path / "snapshot.pt"
    check.save_glm54_snapshot(path, kv, None, length=11, chunk_size=8, num_layers=4, trunk_layers=3)
    saved = torch.load(path, weights_only=True)
    assert saved["positions"] == saved["trunk"].flatten().tolist() == list(range(11))
    assert saved["mtp"].flatten().tolist() == list(range(100, 111))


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

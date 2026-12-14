# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of dp_processes: the process chip sets, a process's environment, mesh and serve loop, and request
dispatch over group processes (threads stand in for the processes). No device."""

from __future__ import annotations

import inspect
import multiprocessing
import os
import pickle
import re
import socket
import threading
from types import SimpleNamespace

import pytest

from ....pipelines.flux3_klein import dp_processes as dp
from ....pipelines.flux3_klein import pipeline_flux3_klein as pl


def test_groups_are_the_disjoint_stride_4_columns():
    assert len(dp.GROUP_PCIE_IDS) == 3
    assert all(len(g) == 8 and all(b - a == 4 for a, b in zip(g, g[1:])) for g in dp.GROUP_PCIE_IDS)
    ids = [i for g in dp.GROUP_PCIE_IDS for i in g]
    assert len(ids) == len(set(ids)) == 24
    assert not set(range(1, 32, 4)) & set(ids)


def test_halves_are_the_two_4x4_column_pairs():
    assert dp.HALF_PCIE_IDS == (
        (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29),
        (2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31),
    )


def test_quarters_are_the_four_2x4_blocks():
    assert dp.QUARTER_PCIE_IDS == tuple(tuple(range(first, first + 8)) for first in (0, 8, 16, 24))


@pytest.mark.parametrize(
    ("pcie_ids", "group_shape", "shape"),
    [
        (dp.QUARTER_PCIE_IDS[3][::-1], (2, 2), (2, 4)),
        (dp.GROUP_PCIE_IDS[0][::-1], (4, 2), (4, 2)),
        (dp.HALF_PCIE_IDS[1][::-1], (4, 2), (4, 4)),
    ],
)
def test_group_env(pcie_ids, group_shape, shape):
    env = dp.group_env(pcie_ids, group_shape)
    assert env == {
        "TT_VISIBLE_DEVICES": ",".join(map(str, sorted(pcie_ids))),
        "TT_MESH_GRAPH_DESC_PATH": str(dp.MESH_GRAPH_DESCRIPTORS[shape]),
    }


@pytest.mark.parametrize(
    ("pcie_ids", "group_shape"),
    [
        ([0, 4, 8, 12, 16, 20, 24, 24], (4, 2)),
        (list(range(12)), (4, 2)),
        (list(range(24)), (4, 2)),
        (list(range(32)), (4, 2)),
    ],
)
def test_a_process_needs_8_or_16_distinct_chips(pcie_ids, group_shape, expect_error):
    with expect_error(ValueError, "8 or 16 distinct chips"):
        dp.group_env(pcie_ids, group_shape)


@pytest.mark.parametrize(("shape", "types"), [((4, 2), "RING, LINE"), ((4, 4), "RING, LINE"), ((2, 4), "LINE, LINE")])
def test_mesh_graph_descriptor_is_one_ring_line_mesh(shape, types):
    text = dp.MESH_GRAPH_DESCRIPTORS[shape].read_text()
    assert re.search(rf"dims: \[ {shape[0]}, {shape[1]} \] dim_types: \[ {types} \]", text)
    assert text.count("mesh_descriptors {") == 1
    assert re.search(r"top_level_instance \{ mesh \{ mesh_descriptor: \"M0\" mesh_id: 0 \} \}", text)


def test_a_group_runs_the_sequence_on_its_ring_axis():
    for shape, (sp_axis, tp_axis) in dp.GROUP_AXES.items():
        if shape == dp.LINE_GROUP_SHAPE:  # no ring: its 2 x 4 block is all lines (descriptor test)
            continue
        types = re.search(r"dim_types: \[ (\w+), (\w+) \]", dp.MESH_GRAPH_DESCRIPTORS[shape].read_text()).groups()
        assert (types[sp_axis], types[tp_axis]) == ("RING", "LINE")


@pytest.mark.parametrize(
    ("shape", "fabric"),
    [((4, 2), "FABRIC_1D_RING"), ((4, 4), "FABRIC_2D_TORUS_Y"), ((2, 4), "FABRIC_1D")],
)
def test_process_mesh_is_opened_as_in_one_process(monkeypatch, shape, fabric):
    import ttnn

    calls = {}
    monkeypatch.setattr(ttnn, "set_fabric_config", lambda config, **kwargs: calls.update(fabric=config, **kwargs))
    monkeypatch.setattr(ttnn, "open_mesh_device", lambda shape, **kwargs: calls.update(shape=shape, **kwargs) or "mesh")
    assert dp.open_group_mesh(shape) == "mesh"
    assert calls["fabric"] == getattr(ttnn.FabricConfig, fabric)
    assert calls["router_config"].max_packet_payload_size_bytes == 8192
    assert tuple(calls["shape"]) == shape
    assert calls["l1_small_size"] == 65536


class FakeMesh:
    def __init__(self, group_shape=dp.GROUP_SHAPE):
        self.group_shape = group_shape

    def create_submeshes(self, shape):
        assert tuple(shape) == self.group_shape
        return ["sub0", "sub1"]


@pytest.mark.parametrize(
    ("groups", "group_shape", "warmup", "sizes"),
    [
        (1, (4, 2), True, ()),
        (1, (4, 2), (1024,), ((1024,),)),
        (2, (4, 2), (1024,), ((1024,),)),
        (2, (2, 2), (1024,), ((1024,),)),
    ],
)
def test_serve_warms_every_group_before_ready_and_closes_the_mesh(monkeypatch, groups, group_shape, warmup, sizes):
    import ttnn

    calls = []

    class FakePipeline:
        def __init__(self, mesh):
            self.mesh = mesh

        def warmup(self, *args):
            calls.append(("warmup", self.mesh, args))

        def generate(self, request):
            return f"{request} on {self.mesh}"

        def close(self):
            calls.append(("close", self.mesh))

    mesh = FakeMesh(group_shape) if groups == 2 else "mesh"
    shape = (group_shape[0], group_shape[1] * groups)
    monkeypatch.setattr(dp, "open_group_mesh", lambda s, *_: mesh if s == shape else None)
    monkeypatch.setattr(
        pl.Flux3KleinPipeline,
        "create",
        classmethod(lambda cls, m, **kw: calls.append(("create", m, kw)) or FakePipeline(m)),
    )
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda m: calls.append(("close_mesh", m)))
    pipes = [multiprocessing.Pipe() for _ in range(groups)]
    thread = threading.Thread(
        target=dp.serve, args=([c for _, c in pipes], {"upsample": False}, warmup, group_shape), daemon=True
    )
    thread.start()
    assert [parent.recv() for parent, _ in pipes] == [("ready", None)] * groups
    meshes = ["sub0", "sub1"] if groups == 2 else ["mesh"]
    kw = {
        "sp_axis": 0,
        "tp_axis": 1,
        "upsample": False,
        "free_other_sizes": warmup is True,  # every size, or one
    }
    if group_shape == dp.LINE_GROUP_SHAPE:
        kw["topology"] = ttnn.Topology.Linear
    assert calls == [("create", m, kw) for m in meshes] + [("warmup", m, sizes) for m in meshes]
    for (parent, _), m in zip(pipes, meshes):
        parent.send("r")
        assert parent.recv() == ("ok", f"r on {m}")
    for parent, _ in pipes:
        parent.send(None)
    thread.join(5)
    assert calls[-groups - 1 :] == [("close", m) for m in meshes] + [("close_mesh", mesh)]


@pytest.mark.parametrize("groups", [1, 2])
def test_open_groups_closes_what_it_built_when_a_group_fails(monkeypatch, groups, expect_error):
    import ttnn

    calls = []

    class FakePipeline:
        def __init__(self, mesh):
            self.mesh = mesh

        def close(self):
            calls.append(("close", self.mesh))

    def create(cls, m, **kw):
        if m == ("sub1" if groups == 2 else "mesh"):
            raise RuntimeError("out of DRAM")
        return FakePipeline(m)

    mesh = FakeMesh(dp.LINE_GROUP_SHAPE) if groups == 2 else "mesh"
    monkeypatch.setattr(dp, "open_group_mesh", lambda s, *_: mesh)
    monkeypatch.setattr(pl.Flux3KleinPipeline, "create", classmethod(create))
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda m: calls.append(("close_mesh", m)))
    with expect_error(RuntimeError, "out of DRAM"):
        dp.open_groups(groups, dp.LINE_GROUP_SHAPE)
    assert calls == ([("close", "sub0")] if groups == 2 else []) + [("close_mesh", mesh)]


def test_open_groups_passes_the_servers_snapshots_through_create(monkeypatch, tmp_path):
    import ttnn

    built = []
    monkeypatch.setattr(dp, "open_group_mesh", lambda s, *_: "mesh")
    monkeypatch.setattr(pl, "resolve_weights_dir", lambda model: pytest.fail("snapshots were given"))
    monkeypatch.setattr(pl.Flux3KleinPipeline, "__init__", lambda self, m, **kw: built.append((m, kw)))
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda m: None)
    mesh, pipelines = dp.open_groups(1, snapshots={"distilled": tmp_path}, upsample=False)
    assert mesh == "mesh" and len(pipelines) == 1
    assert built[0][1]["snapshots"] == {"distilled": tmp_path} and built[0][1]["upsample"] is False


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, True),
        ({"sizes": (1024, 2048, 4096)}, True),
        ({"sizes": (1024,)}, False),
        ({"sizes": (2048, 2048)}, False),
        ({"sizes": (1024, 4096), "free_other_sizes": False}, False),
    ],
)
def test_open_groups_frees_other_sizes_only_when_serving_more_than_one(monkeypatch, kwargs, expected):
    import ttnn

    built = []
    monkeypatch.setattr(dp, "open_group_mesh", lambda s, *_: "mesh")
    monkeypatch.setattr(pl.Flux3KleinPipeline, "create", classmethod(lambda cls, m, **kw: built.append(kw)))
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda m: None)
    dp.open_groups(1, **kwargs)
    assert built[0]["free_other_sizes"] is expected


def _explode():
    raise ValueError("cannot rebuild")


class Unpicklable:
    def __reduce__(self):
        return (_explode, ())


@pytest.mark.filterwarnings(
    "ignore::pytest.PytestUnhandledThreadExceptionWarning"
)  # the loop's error, logged by the thread
def test_a_request_loop_that_dies_closes_its_pipe(monkeypatch, expect_error):
    import ttnn

    class FakePipeline:
        def generate(self, request):
            return request

        def close(self):
            pass

    monkeypatch.setattr(dp, "open_group_mesh", lambda shape, *_: "mesh")
    monkeypatch.setattr(pl.Flux3KleinPipeline, "create", classmethod(lambda cls, m, **kw: FakePipeline()))
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda m: None)
    parent, child = multiprocessing.Pipe()
    thread = threading.Thread(target=dp.serve, args=([child], {}, False), daemon=True)
    thread.start()
    assert parent.recv() == ("ready", None)
    parent.send(Unpicklable())  # pickles here, fails to unpickle in the request loop
    assert parent.poll(5)
    with expect_error(EOFError, "^$"):
        parent.recv()
    thread.join(5)
    assert not thread.is_alive()


class Affinity:
    """The starting thread's CPUs, as os.sched_getaffinity / sched_setaffinity see them; `siblings` writes each CPU's
    hyperthread siblings where cpu_sets reads them."""

    def __init__(self, monkeypatch, tmp_path, cpus):
        self.cpus, self.sets, self._dir = set(cpus), [], tmp_path
        monkeypatch.setattr(dp.os, "sched_getaffinity", lambda pid: set(self.cpus), raising=False)
        monkeypatch.setattr(dp.os, "sched_setaffinity", self._set, raising=False)
        monkeypatch.setattr(dp, "CPU_SIBLINGS", str(tmp_path / "cpu{}"))

    def _set(self, pid, cpus):
        self.sets.append(set(cpus))
        self.cpus = set(cpus)

    def siblings(self, cores: int, threads: int = 2) -> None:
        """Linux's numbering: core c is CPUs c, c + cores, ..."""
        for cpu in range(cores * threads):
            core = cpu % cores
            (self._dir / f"cpu{cpu}").write_text(",".join(str(core + t * cores) for t in range(threads)) + "\n")


@pytest.fixture
def affinity(monkeypatch, tmp_path):
    return Affinity(monkeypatch, tmp_path, range(96))


class ThreadProcess:
    """A process as a thread; keeps the environment and the CPUs it was started with."""

    def __init__(self, target, args, daemon):
        self.args = args
        self._thread = threading.Thread(target=target, args=args, daemon=daemon)

    def start(self):
        self.cpus = dp.os.sched_getaffinity(0)
        self.env = {
            key: os.environ.get(key)
            for key in (
                "TT_VISIBLE_DEVICES",
                "TT_MESH_GRAPH_DESC_PATH",
                "TT_METAL_EXECUTOR_THREADS",
            )
        }
        self._thread.start()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def is_alive(self):
        return self._thread.is_alive()


class ThreadEnd:
    """A child pipe end the parent's close() leaves open (a thread shares it, a process has its own copy); die() shuts
    it down as a crashed process's exit would (a plain close leaves the socket open under a recv blocked in another
    thread).
    """

    def __init__(self, conn):
        self._conn = conn
        self.send, self.recv = conn.send, conn.recv

    def die(self):
        with socket.socket(fileno=os.dup(self._conn.fileno())) as end:
            end.shutdown(socket.SHUT_RDWR)
        self._conn.close()

    def close(self):
        pass


class ThreadContext:
    Process = ThreadProcess

    @staticmethod
    def Pipe():
        parent, child = multiprocessing.Pipe()
        return parent, ThreadEnd(child)


def fake_serve(conns, pipeline_kwargs, warmup, group_shape, depth=1):
    if pipeline_kwargs.get("fail_start"):
        for conn in conns:
            conn.send(("error", "RuntimeError: no mesh"))
        return

    def answer(conn, group):
        conn.send(("ready", None))
        try:
            while (request := conn.recv()) is not None:
                if request in ("die", "die_process"):
                    for c in [c for c in conns if c is not conn] if request == "die_process" else []:
                        c.die()
                    conn.die()  # last, so the parent sees this EOF only after the siblings are closed
                    return
                conn.send(
                    ("error", "ValueError: bad size") if request == "bad" else ("ok", (request, f"{id(conns)}/{group}"))
                )
        except (EOFError, OSError, TypeError):  # a sibling thread shut this end down ("die_process")
            pass

    threads = [threading.Thread(target=answer, args=(conn, i), daemon=True) for i, conn in enumerate(conns)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


@pytest.fixture
def thread_groups(monkeypatch, affinity):
    monkeypatch.setattr(dp.multiprocessing, "get_context", lambda method: ThreadContext)
    monkeypatch.setattr(dp, "serve", fake_serve)


@pytest.fixture
def groups(thread_groups):
    with dp.Flux3KleinProcessGroups(dp.GROUP_PCIE_IDS, warmup=(1024,)) as groups:
        yield groups


@pytest.fixture
def halves(thread_groups):
    with dp.Flux3KleinProcessGroups(dp.HALF_PCIE_IDS, warmup=(1024,)) as groups:
        yield groups


def test_each_process_sees_only_its_chips_and_gets_the_warmup(thread_groups, monkeypatch):
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "parent")
    monkeypatch.delenv("TT_MESH_GRAPH_DESC_PATH", raising=False)
    with dp.Flux3KleinProcessGroups(dp.GROUP_PCIE_IDS, warmup=(1024,)) as groups:
        assert [p.env["TT_VISIBLE_DEVICES"] for p in groups._processes] == [
            ",".join(map(str, g)) for g in dp.GROUP_PCIE_IDS
        ]
        assert {p.env["TT_MESH_GRAPH_DESC_PATH"] for p in groups._processes} == {str(dp.MESH_GRAPH_DESCRIPTORS[(4, 2)])}
        assert {p.args[2] for p in groups._processes} == {(1024,)}
    assert os.environ["TT_VISIBLE_DEVICES"] == "parent"
    assert "TT_MESH_GRAPH_DESC_PATH" not in os.environ


def test_two_processes_of_two_groups(halves):
    assert [p.env["TT_MESH_GRAPH_DESC_PATH"] for p in halves._processes] == [str(dp.MESH_GRAPH_DESCRIPTORS[(4, 4)])] * 2
    assert [len(p.args[0]) for p in halves._processes] == [2, 2]
    assert halves.alive_groups == 4
    results = halves.generate([f"r{i}" for i in range(12)])
    assert [r for r, _ in results] == [f"r{i}" for i in range(12)]
    assert len({group for _, group in results}) == 4


def test_four_processes_of_two_dp8_groups_split_the_cpus_and_executor_threads(thread_groups, affinity, monkeypatch):
    monkeypatch.delenv("TT_METAL_EXECUTOR_THREADS", raising=False)
    affinity.siblings(48)
    with dp.Flux3KleinProcessGroups(dp.QUARTER_PCIE_IDS, group_shape=(2, 2), warmup=(1024,)) as dp8:
        assert [p.env["TT_VISIBLE_DEVICES"] for p in dp8._processes] == [
            ",".join(map(str, q)) for q in dp.QUARTER_PCIE_IDS
        ]
        assert {p.env["TT_MESH_GRAPH_DESC_PATH"] for p in dp8._processes} == {str(dp.MESH_GRAPH_DESCRIPTORS[(2, 4)])}
        assert [p.cpus for p in dp8._processes] == [
            set(range(c, c + 12)) | set(range(c + 48, c + 60)) for c in (0, 12, 24, 36)
        ]
        assert {p.env["TT_METAL_EXECUTOR_THREADS"] for p in dp8._processes} == {"24"}
        assert dp8.alive_groups == 8
    assert "TT_METAL_EXECUTOR_THREADS" not in os.environ
    assert affinity.cpus == set(range(96))


def test_cpu_sets_split_whole_cores_as_evenly_as_they_go(affinity):
    affinity.cpus = set(range(10))  # no sibling files: a core per CPU
    assert dp.cpu_sets(4) == [{0, 1, 2}, {3, 4, 5}, {6, 7}, {8, 9}]


def test_cpu_sets_keep_to_the_allowed_cpus(affinity):
    affinity.siblings(8)
    affinity.cpus = {2, 3, 4, 5, 10, 11, 12}  # core 5's sibling 13 is not allowed
    assert dp.cpu_sets(2) == [{2, 10, 3, 11}, {4, 12, 5}]


def test_a_cpu_with_an_unreadable_sibling_list_is_its_own_core(affinity, tmp_path):
    affinity.siblings(4)
    (tmp_path / "cpu1").write_text("\n")
    affinity.cpus = set(range(8))
    assert dp.cpu_sets(2) == [{0, 4, 1, 2, 6}, {3, 7, 5}]  # 5 is a core of its own: its sibling 1 is taken


@pytest.mark.parametrize(("value", "split"), [("1", False), ("0", True), ("", True)])
def test_numa_based_affinity_leaves_the_processes_unbound(affinity, monkeypatch, value, split):
    monkeypatch.setenv("TT_METAL_NUMA_BASED_AFFINITY", value)
    assert (dp.cpu_sets(4) is not None) == split


def test_too_few_cores_leave_the_processes_unbound(thread_groups, affinity, monkeypatch):
    monkeypatch.delenv("TT_METAL_EXECUTOR_THREADS", raising=False)
    affinity.siblings(5)  # 5 cores for 3 processes
    affinity.cpus = set(range(10))
    with dp.Flux3KleinProcessGroups(dp.GROUP_PCIE_IDS, warmup=(1024,)) as groups:
        assert [p.cpus for p in groups._processes] == [set(range(10))] * 3
        assert {p.env["TT_METAL_EXECUTOR_THREADS"] for p in groups._processes} == {"8"}
    assert all(cpus == set(range(10)) for cpus in affinity.sets)


def test_a_set_executor_thread_count_wins(thread_groups, monkeypatch):
    monkeypatch.setenv("TT_METAL_EXECUTOR_THREADS", "5")
    with dp.Flux3KleinProcessGroups(dp.GROUP_PCIE_IDS, warmup=(1024,)) as groups:
        assert {p.env["TT_METAL_EXECUTOR_THREADS"] for p in groups._processes} == {"5"}


def test_requests_are_answered_in_order_across_groups(groups):
    results = groups.generate([f"r{i}" for i in range(9)])
    assert [r for r, _ in results] == [f"r{i}" for i in range(9)]
    assert len({group for _, group in results}) > 1


def test_a_burst_goes_to_the_groups_holding_the_fewest(groups):
    held = [groups._acquire() for _ in range(6)]
    assert sorted(held.count(conn) for conn in groups._conns) == [2, 2, 2]
    for conn in sorted(held, key=lambda conn: conn is held[0]):  # one group's requests finish last
        groups._release(conn)
    burst = [groups._acquire() for _ in range(6)]
    assert sorted(burst.count(conn) for conn in groups._conns) == [2, 2, 2]
    for conn in burst:
        groups._release(conn)


def test_a_failed_request_raises_and_the_group_keeps_serving(groups, expect_error):
    with expect_error(RuntimeError, "bad size"):
        groups.submit("bad").result()
    assert groups.alive_groups == 3
    assert [r for r, _ in groups.generate(["a", "b", "c", "d"])] == ["a", "b", "c", "d"]


def test_a_dead_group_fails_its_request_and_is_dropped(groups, expect_error):
    with expect_error(RuntimeError, "died"):
        groups.submit("die").result(timeout=10)
    assert groups.alive_groups == 2
    results = groups.generate([f"r{i}" for i in range(8)])
    assert [r for r, _ in results] == [f"r{i}" for i in range(8)]
    assert len({group for _, group in results}) == 2


def test_a_dead_two_group_process_fails_only_the_request_it_held(halves, expect_error):
    with expect_error(RuntimeError, "died"):
        halves.submit("die_process").result(timeout=10)
    results = [
        halves.submit(f"r{i}").result(timeout=10) for i in range(8)
    ]  # the dead idle sibling's turn goes elsewhere
    assert [r for r, _ in results] == [f"r{i}" for i in range(8)]
    assert halves.alive_groups == 2
    assert len({group for _, group in results}) == 2


def test_a_request_that_does_not_pickle_keeps_its_group(groups, expect_error):
    with expect_error((AttributeError, pickle.PicklingError), "pickle"):
        groups.submit(lambda: None).result(timeout=10)
    assert groups.alive_groups == 3
    results = groups.generate([f"r{i}" for i in range(9)])
    assert len({group for _, group in results}) == 3


def test_dp4_and_dp8_groups_default_to_the_throughput_serve(thread_groups):
    def serve_args(processes=dp.HALF_PCIE_IDS, **kwargs):
        with dp.Flux3KleinProcessGroups(processes, warmup=(1024,), **kwargs) as groups:
            return {(p.args[4], p.args[1].get("text_batch")) for p in groups._processes}

    assert serve_args() == {(8, 4)}
    assert serve_args(depth=1) == {(1, None)}
    assert serve_args(text_batch=2) == {(8, 2)}
    assert serve_args(upsample=True) == {(1, 1)}
    assert serve_args(dp.QUARTER_PCIE_IDS, group_shape=(2, 2)) == {(8, 2)}
    assert serve_args(dp.QUARTER_PCIE_IDS, group_shape=(2, 2), depth=1) == {(1, None)}


def test_requests_fail_instead_of_hanging_once_every_group_is_dead(groups, expect_error):
    for _ in range(3):
        with expect_error(RuntimeError, "died"):
            groups.submit("die").result(timeout=10)
    assert groups.alive_groups == 0
    with expect_error(RuntimeError, "no group process is alive"):
        groups.submit("a").result(timeout=10)


def test_close_stops_every_process(thread_groups):
    for layout in (dp.GROUP_PCIE_IDS, dp.HALF_PCIE_IDS):
        groups = dp.Flux3KleinProcessGroups(layout)
        processes = list(groups._processes)
        groups.close()
        assert not any(p.is_alive() for p in processes)


def test_a_process_that_fails_to_start_fails_the_constructor(thread_groups, expect_error):
    with expect_error(RuntimeError, "no mesh"):
        dp.Flux3KleinProcessGroups(dp.HALF_PCIE_IDS, fail_start=True)


def test_processes_may_not_share_chips(expect_error):
    with expect_error(ValueError, "share chips"):
        dp.Flux3KleinProcessGroups([dp.GROUP_PCIE_IDS[0], dp.HALF_PCIE_IDS[0]])


def test_no_chip_sets_is_dp4():
    default = inspect.signature(dp.Flux3KleinProcessGroups).parameters["processes"].default
    assert default == dp.HALF_PCIE_IDS


@pytest.mark.parametrize(
    ("mesh_shape", "tp_axis", "topology", "fabric", "ring_axes", "request", "tp_rs"),
    [
        # DP8's (2, 2) group on FABRIC_1D: proj_out's reduce-scatter runs the fused 2-device Ring
        ((2, 2), 1, "Linear", "FABRIC_1D", (), "Linear", "Ring"),
        ((4, 8), 0, "Linear", "FABRIC_1D", (), "Linear", "Linear"),  # a 4-chip TP axis: a Linear request stays Linear
        # DP4's (4, 2) group on FABRIC_1D_RING: the SP axis rings, so the default request reads Ring (what the fused
        # all-gather matmul gate takes) and the pair rule rings the TP pair's reduce-scatter
        ((4, 2), 1, None, "FABRIC_1D_RING", (0,), "Ring", "Ring"),
    ],
    ids=["dp8_pair", "linear_4x8", "dp4_default"],
)
def test_dit_ccl_manager_rings_the_reduce_scatter_on_a_linear_tp_pair(
    monkeypatch, mesh_shape, tp_axis, topology, fabric, ring_axes, request, tp_rs
):
    """A real CCLManager without a device: no sub-device or semaphores, `fabric` wrapping only `ring_axes`, and 2
    forwarding links per pair."""
    import ttnn

    from ....parallel.manager import CCLManager, CCLOp

    monkeypatch.setattr(CCLManager, "_init_subdevice", lambda self: None)
    monkeypatch.setattr(CCLManager, "_init_semaphores", lambda self: None)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh_device: None)
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda mesh_device=None: getattr(ttnn.FabricConfig, fabric))
    monkeypatch.setattr(
        ttnn,
        "get_axis_topology",
        lambda mesh_device, fabric, axis: ttnn.Topology.Ring if axis in ring_axes else ttnn.Topology.Linear,
    )
    monkeypatch.setattr(ttnn, "get_num_links", lambda mesh_device, axis: 2)
    mesh = SimpleNamespace(shape=ttnn.MeshShape(*mesh_shape))
    ccl = pl.dit_ccl_manager(
        mesh, num_links=2, topology=None if topology is None else getattr(ttnn.Topology, topology), tp_axis=tp_axis
    )
    assert ccl.topology == getattr(ttnn.Topology, request)  # what ColParallelLinear's fused all-gather gate reads
    assert ccl.get_topology(tp_axis, CCLOp.REDUCE_SCATTER) == getattr(ttnn.Topology, tp_rs)
    assert ccl.get_topology(tp_axis) == ttnn.Topology.Linear  # every other op on the TP axis stays a line
    if tp_rs == "Ring":
        assert ccl.get_num_links(tp_axis, CCLOp.REDUCE_SCATTER) == 1  # half the pair's 2 links
